/******************************************************************************
 * File:        sim.cu
 * Author:      Duncan Byrne
 * Institution: University of Colorado Boulder
 * Department:  Aerospace Engineering Sciences
 * Email:       duncan.byrne@colorado.edu
 * Date:        2025-11-07
 *
 * Description:
 *    Generates radargram over surface given a faceted surface and param file
 *
 * Compilation:
 *    nvcc sim.cu -O3 -lineinfo -o sim -lcufft
 * 
 * Run:
 *    ./sim [parameter_file.json] [facet_file.fct] [target_file.txt] [output_file_prefix]
 *
 * Notes:
 *    Requires cufft library. 
 *
 ******************************************************************************/

#include "sim.cuh"
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include <cstdlib>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <system_error>
#include <stdexcept>
#include <sys/resource.h>

// Defined once here; sim.cuh exposes these to other translation units.
struct timeval t1, t2;

// some macros 
#define uChar unsigned char

namespace fs = std::filesystem;

// exit codes (values follow BSD sysexits.h)
enum SimExit : int {
    SIM_OK             = 0,
    SIM_ERR_USAGE      = 64,  // bad/missing/unknown command-line arguments
    SIM_ERR_NO_INPUT   = 66,  // an input file is missing or not a regular file
    SIM_ERR_BAD_OUTDIR = 73,  // output location is not a usable directory
    SIM_ERR_DATA       = 65,  // malformed/invalid input data or parameters
    SIM_ERR_IO         = 74,  // output or other runtime I/O failure
    SIM_ERR_RUNTIME    = 70   // allocation/CUDA/runtime failure
};

static int requireFile(const std::string& path, const char* what) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        std::cerr << "error: " << what << " '" << path
                  << "' does not exist or is not a regular file" << std::endl;
        return SIM_ERR_NO_INPUT;
    }
    return SIM_OK;
}


class CudaAllocationError : public std::runtime_error {
public:
    explicit CudaAllocationError(const std::string& message) : std::runtime_error(message) {}
};

class HostAllocationError : public std::bad_alloc {
    std::string message_;
public:
    explicit HostAllocationError(const std::string& message) : message_(message) {}
    const char* what() const noexcept override { return message_.c_str(); }
};

struct AllocationTracker {
    size_t totalBytes = 0;

    void add(size_t bytes) {
        totalBytes += bytes;
    }
};

static AllocationTracker hostAllocations;
static AllocationTracker deviceAllocations;

static size_t checkedAllocationBytes(size_t count, size_t elementSize, const char* label) {
    if (elementSize != 0 && count > std::numeric_limits<size_t>::max() / elementSize)
        throw std::overflow_error(std::string("Allocation size overflow for ") + label);
    return count * elementSize;
}

template <typename T>
static T* hostMalloc(size_t count, const char* label) {
    if (count == 0) return nullptr;
    const size_t bytes = checkedAllocationBytes(count, sizeof(T), label);
    T* ptr = static_cast<T*>(std::malloc(bytes));
    if (!ptr) {
        std::ostringstream message;
        message << "malloc failed for '" << label << "' (" << bytes / (1024.0 * 1024.0)
                << " MiB requested).";
        throw HostAllocationError(message.str());
    }
    hostAllocations.add(bytes);
    return ptr;
}

template <typename T>
static void deviceMalloc(T** ptr, size_t bytes, const char* label) {
    if (bytes == 0) {
        *ptr = nullptr;
        return;
    }
    const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (status != cudaSuccess) {
        std::ostringstream message;
        message << "cudaMalloc failed for " << label << " (" << bytes / (1024.0 * 1024.0)
                << " MiB): " << cudaGetErrorString(status);
        throw CudaAllocationError(message.str());
    }
    deviceAllocations.add(bytes);
}

#define CUDA_MALLOC(pointer, byteCount) deviceMalloc((pointer), static_cast<size_t>(byteCount), #pointer)

using InputFile = std::unique_ptr<FILE, int(*)(FILE*)>;

static InputFile openInputFile(const std::string& path, const char* description) {
    errno = 0;
    FILE* file = std::fopen(path.c_str(), "r");
    if (!file) {
        std::ostringstream message;
        message << "Could not open " << description << " '" << path << "': "
                << std::strerror(errno);
        throw std::ios_base::failure(message.str());
    }
    return InputFile(file, &std::fclose);
}

static int countInputRows(FILE* file, const char* description, bool allowZero = false) {
    const int rows = count_lines(file);
    if (rows < 0)
        throw std::ios_base::failure(std::string("I/O error while counting rows in ") + description);
    if (!allowZero && rows == 0)
        throw std::runtime_error(std::string(description) + " is empty.");
    return rows;
}

// timing
void startTimer() { gettimeofday(&t1, 0); }
void reportTime(const char* msg) {
    gettimeofday(&t2, 0);
    // report the amount of time in ms
    float dt = (t2.tv_sec - t1.tv_sec) * 1e3 + (t2.tv_usec - t1.tv_usec) * 1e-3;
    std::cout << msg << " took " << dt << " ms." << std::endl;
    gettimeofday(&t1, 0);
}
float reportTimeNum(){
    gettimeofday(&t2, 0);
    // report the amount of time in ms
    float dt = (t2.tv_sec - t1.tv_sec) * 1e3 + (t2.tv_usec - t1.tv_usec) * 1e-3;
    return dt;
}

void showMemAlloc()
{
    const double mib = 1024.0 * 1024.0;

    std::cout << "\n=== Memory Allocation Summary ===" << std::endl;

    std::cout << std::fixed << std::setprecision(2)
              << "CPU memory allocated: "
              << hostAllocations.totalBytes / mib << " MiB"
              << std::endl;

    std::cout << "GPU memory allocated: "
              << deviceAllocations.totalBytes / mib << " MiB"
              << std::endl;

    std::cout << "==================================\n" << std::endl;
}

int main(int argc, const char* argv_in[])
{

    // --- COMMAND-LINE PARSING ---
    // -h/--help and -v/--version are added automatically by argparse; both exit with 0.
    argparse::ArgumentParser program("sim", "0.1.2", argparse::default_arguments::all);
    program.add_description("Generates a radargram over a faceted surface with subsurface point targets.");

    program.add_argument("parameter_file")
        .help("JSON simulation parameter file");
    program.add_argument("facet_file")
        .help("facet file (.fct); When coherent_incoherent_output is specified, it is a text file listing one .fct path per line (a surface ensemble).");
    program.add_argument("target_file")
        .help("subsurface target file (.txt)");
    program.add_argument("output_prefix")
        .help("existing directory to write the s??????.txt traces to");
    program.add_argument("--overwrite")
        .help("re-simulate every trace and overwrite existing output; "
              "without it, sources whose output file already exists are skipped")
        .default_value(false).implicit_value(true);
    program.add_argument("--start")
        .help("first source index to simulate (inclusive, default 0)")
        .scan<'i', int>().default_value(0);
    program.add_argument("--end")
        .help("last source index to simulate (inclusive, default: last source)")
        .scan<'i', int>();

    program.add_epilog("Exit codes: 0 ok, 64 bad arguments, 65 invalid input data/parameters, 66 input file error, 70 runtime/CUDA allocation error, 73 bad output directory, 74 output I/O error.");


    try {
        program.parse_args(argc, argv_in);
    } catch (const std::exception& err) {
        std::cerr << "error: " << err.what() << "\n\n" << program;
        return SIM_ERR_USAGE;
    }

    // --- VALIDATE ARGUMENT VALUES ---
    const std::string parPath    = program.get<std::string>("parameter_file");
    const std::string facetPath  = program.get<std::string>("facet_file");
    const std::string targetPath = program.get<std::string>("target_file");
    const std::string outPath    = program.get<std::string>("output_prefix");

    if (int rc = requireFile(parPath,    "parameter file")) return rc;
    if (int rc = requireFile(facetPath,  "facet file"))     return rc;
    if (int rc = requireFile(targetPath, "target file"))    return rc;

    {
        std::error_code ec;
        if (!fs::is_directory(outPath, ec)) {
            std::cerr << "error: output location '" << outPath
                      << "' does not exist or is not a directory" << std::endl;
            return SIM_ERR_BAD_OUTDIR;
        }
    }

    const bool overwrite = program.get<bool>("--overwrite");
    const int  startIdx  = program.get<int>("--start");
    const bool endGiven  = program.is_used("--end");
    int        endIdx    = endGiven ? program.get<int>("--end") : -1;

    if (startIdx < 0 || (endGiven && endIdx < startIdx)) {
        std::cerr << "error: need 0 <= --start <= --end (got start=" << startIdx
                  << ", end=" << endIdx << ")\n\n" << program;
        return SIM_ERR_USAGE;
    }

    // this is a quick fix so the rest of the code still sees the same 4 positionals 
    // at argv[1]..argv[4]. this should likely be changed in the future to something
    // more robust
    const char* argv[5] = { argv_in[0], parPath.c_str(), facetPath.c_str(),
                            targetPath.c_str(), outPath.c_str() };

    try {
    std::cout << "Using parameter file: " << argv[1] << std::endl;
    std::cout << "Exporting to: " << argv[4] << std::endl;

    // Program-level timer: start
    struct timeval prog_t1, prog_t2;
    gettimeofday(&prog_t1, 0);

    SimulationParameters par;
    checkFileExists(argv[1]);
    par = parseSimulationParameters(argv[1]);


    // --- LOAD SOURCES ---

    bool sourceFileProvided = false;

    float *h_sx = nullptr, *h_sy = nullptr, *h_sz = nullptr;
    float *h_snx = nullptr, *h_sny = nullptr, *h_snz = nullptr;

    if (par.source_path_file != "NONE") {

        sourceFileProvided = true;

        // first open the source file
        const char* source_filename;
        source_filename = par.source_path_file.c_str();
        std::cout << "Using source file: " << source_filename << std::endl;
        checkFileExists(source_filename);
        InputFile sourceFile = openInputFile(source_filename, "source file");

        // report number of sources
        par.ns = countInputRows(sourceFile.get(), "source file");
        std::cout << "Found " << par.ns << " sources in " << source_filename << std::endl;

        // allocate memory for source arrays
        h_sx  = hostMalloc<float>(par.ns, "source x");
        h_sy  = hostMalloc<float>(par.ns, "source y");
        h_sz  = hostMalloc<float>(par.ns, "source z");
        h_snx = hostMalloc<float>(par.ns, "source normal x");
        h_sny = hostMalloc<float>(par.ns, "source normal y");
        h_snz = hostMalloc<float>(par.ns, "source normal z");

        loadSourceFile(sourceFile.get(), par.ns,
                       h_sx, h_sy, h_sz, h_snx, h_sny, h_snz);

    }

    // check to see if source count is valid
    if (!endGiven) endIdx = par.ns - 1;
    if (startIdx >= par.ns || endIdx >= par.ns) {
        std::cerr << "error: requested range [" << startIdx << ", " << endIdx
                  << "] is outside the " << par.ns << " available sources (valid: 0-"
                  << par.ns - 1 << ")" << std::endl;
        return SIM_ERR_USAGE;
    }


    // --- LOAD GAIN PATTERN ---

    bool gainPatternProvided = false;

    float *h_gRefl; float *h_gRefr;

    if (par.gainFile != "NONE") {
    
        gainPatternProvided = true;

        // first open the gain file
        const char* gain_filename;
        gain_filename = par.gainFile.c_str();
        checkFileExists(gain_filename);
        InputFile gainFile = openInputFile(gain_filename, "gain pattern file");
        const int gainRows = countInputRows(gainFile.get(), "gain pattern file");
        if (gainRows != par.ns) {
            std::ostringstream message;
            message << "Gain pattern file has " << gainRows << " rows, but there are " << par.ns << " sources.";
            throw std::runtime_error(message.str());
        }

        h_gRefl = hostMalloc<float>(par.ns, "surface gain pattern");
        h_gRefr = hostMalloc<float>(par.ns, "subsurface gain pattern");
        loadGainFile(gainFile.get(), par.ns, h_gRefl, h_gRefr);

    }


    // --- LOAD TARGETS ---

    // variables for aperture calculation
    float tvc_x, tvc_y, tvc_z;
    float tvc_mag;
    float th_target;

    // first open the target file
    const char* target_filename;
    target_filename = argv[3];
    std::cout << "Using target file: " << argv[3] << std::endl;
    checkFileExists(target_filename);
    InputFile targetFile = openInputFile(target_filename, "target file");
    const int targetRows = countInputRows(targetFile.get(), "target file");
    if (targetRows < 1) throw std::runtime_error("Target file must begin with a header row.");
    const int ntargets = targetRows;
    // report number of targets
    std::cout << "Found " << ntargets << " targets in " << target_filename << std::endl;
    
    // allocate memory for target arrays
    // target coordinates
    float* h_tx = hostMalloc<float>(ntargets, "target x");
    float* h_ty = hostMalloc<float>(ntargets, "target y");
    float* h_tz = hostMalloc<float>(ntargets, "target z");
    float* h_tnx = hostMalloc<float>(ntargets, "target normal x");
    float* h_tny = hostMalloc<float>(ntargets, "target normal y");
    float* h_tnz = hostMalloc<float>(ntargets, "target normal z");
    uChar* h_ttype = hostMalloc<uChar>(ntargets, "target type");

    loadTargetFile(targetFile.get(), ntargets, h_tx, h_ty, h_tz, h_tnx, h_tny, h_tnz, h_ttype);
    targetFile.reset();

    // Create device targets only when there are target rows. Zero-byte cudaMalloc
    // requests are invalid on some CUDA runtimes.
    float* d_tx = nullptr; float* d_ty = nullptr; float* d_tz = nullptr;
    bool* d_tInApt = nullptr;
    bool* h_tInApt = nullptr;
    if (ntargets > 0) {
        CUDA_MALLOC(&d_tx, static_cast<size_t>(ntargets) * sizeof(float));
        CUDA_MALLOC(&d_ty, static_cast<size_t>(ntargets) * sizeof(float));
        CUDA_MALLOC(&d_tz, static_cast<size_t>(ntargets) * sizeof(float));
        cudaMemcpy(d_tx, h_tx, static_cast<size_t>(ntargets) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ty, h_ty, static_cast<size_t>(ntargets) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tz, h_tz, static_cast<size_t>(ntargets) * sizeof(float), cudaMemcpyHostToDevice);

        h_tInApt = hostMalloc<bool>(ntargets, "target aperture mask (CPU)");
        std::memset(h_tInApt, 0, static_cast<size_t>(ntargets) * sizeof(bool));
        CUDA_MALLOC(&d_tInApt, static_cast<size_t>(ntargets) * sizeof(bool));
        cudaMemcpy(d_tInApt, h_tInApt, static_cast<size_t>(ntargets) * sizeof(bool), cudaMemcpyHostToDevice);
    }
                    
    // --- LOAD FACETS ---

    // first open facet file
    const char* filename;

    // Facet input. Normally one .fct file. With coherent_incoherent_output the
    // argument is instead a text file listing one .fct path per line: an ensemble
    // of statistically equivalent surface realizations (same grid, same facet count).
    std::vector<std::string> facetFiles;
    if (par.coh_inc_output) {
        checkFileExists(argv[2]);
        std::ifstream lst(argv[2]);
        if (!lst.is_open()) throw std::ios_base::failure(std::string("Could not open facet-list file '") + argv[2] + "'");
        std::string line;
        while (std::getline(lst, line)) {
            const size_t first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos) continue;
            const size_t last = line.find_last_not_of(" \t\r");
            facetFiles.push_back(line.substr(first, last - first + 1));
        }
        if (lst.bad()) throw std::runtime_error(std::string("I/O error while reading facet-list file '") + argv[2] + "'");
        if (facetFiles.size() < 2)
            throw std::runtime_error(std::string("coherent_incoherent_output requires a list of at least two facet files: '") + argv[2] + "'");
        std::cout << "Using facet list:     " << argv[2] << " (" << facetFiles.size() << " realizations)" << std::endl;
    } else {
        facetFiles.push_back(argv[2]);
        std::cout << "Using facet file:     " << argv[2] << std::endl;
    }
    if (facetFiles.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Facet ensemble contains too many files for the simulation's integer indexing.");
    const int nReal = static_cast<int>(facetFiles.size());
    filename = facetFiles[0].c_str();

    // load file and count facets
    checkFileExists(filename);
    InputFile facetFile = openInputFile(filename, "facet file");
    const int totFacets = countInputRows(facetFile.get(), "facet file");
    std::cout << "Found " << totFacets << " facets in " << filename << std::endl;

    // allocate host memory for facet arrays
    // one contiguous block of 12 arrays per surface realization; realization 0
    // is what the original h_f* pointers refer to
    std::vector<float*> h_blk(nReal, nullptr);
    for (int r = 0; r < nReal; r++) {
        const std::string allocationName = "facet realization " + std::to_string(r) + " (12 arrays)";
        h_blk[r] = hostMalloc<float>(12 * static_cast<size_t>(totFacets), allocationName.c_str());
    }
    float *h_fx  = h_blk[0] + 0  * (size_t)totFacets;
    float *h_fy  = h_blk[0] + 1  * (size_t)totFacets;
    float *h_fz  = h_blk[0] + 2  * (size_t)totFacets;
    float *h_fnx = h_blk[0] + 3  * (size_t)totFacets;
    float *h_fny = h_blk[0] + 4  * (size_t)totFacets;
    float *h_fnz = h_blk[0] + 5  * (size_t)totFacets;
    float *h_fux = h_blk[0] + 6  * (size_t)totFacets;
    float *h_fuy = h_blk[0] + 7  * (size_t)totFacets;
    float *h_fuz = h_blk[0] + 8  * (size_t)totFacets;
    float *h_fvx = h_blk[0] + 9  * (size_t)totFacets;
    float *h_fvy = h_blk[0] + 10 * (size_t)totFacets;
    float *h_fvz = h_blk[0] + 11 * (size_t)totFacets;

    startTimer();

    loadFacetFile(facetFile.get(), totFacets,
                  h_fx, h_fy, h_fz, 
                  h_fnx, h_fny, h_fnz, 
                  h_fux, h_fuy, h_fuz,
                  h_fvx, h_fvy, h_fvz);

    reportTime("Loading facets and their bases");
    facetFile.reset();

    // load the remaining surface realizations (ensemble mode)
    for (int r = 1; r < nReal; r++) {
        checkFileExists(facetFiles[r].c_str());
        InputFile fr = openInputFile(facetFiles[r], "ensemble facet file");
        const int realizationRows = countInputRows(fr.get(), "ensemble facet file");
        if (realizationRows != totFacets) {
            std::ostringstream message;
            message << "Ensemble facet file '" << facetFiles[r] << "' contains " << realizationRows
                    << " rows, but the first realization contains " << totFacets << ".";
            throw std::runtime_error(message.str());
        }
        float* b = h_blk[r];
        const size_t T = totFacets;
        loadFacetFile(fr.get(), totFacets, b, b + T, b + 2*T, b + 3*T, b + 4*T, b + 5*T,
                      b + 6*T, b + 7*T, b + 8*T, b + 9*T, b + 10*T, b + 11*T);
    }

    // estimate the number of illuminated facets
    int nfacets;
    if (!sourceFileProvided) {
        nfacets = nIlluminatedFacets(par.sz, 0, par.fs, par.aperture, par.buff);
    } else {
        // if a source file is provided, use the altitude parameter for estimation
        if (par.altitude != 0.0f) {
            nfacets = nIlluminatedFacets(par.altitude, 0, par.fs, par.aperture, par.buff);
        } else {
            std::cout << "WARNING: No altitude parameter provided; using total facet count" << std::endl;
            nfacets = totFacets;
        }
    }

    if (nfacets <= 0) throw std::runtime_error("The illuminated-facet estimate is zero; check aperture, altitude, facet size, and buffer parameters.");

    // you cannot have more facets illuminated than exist
    if (nfacets > totFacets) {
        nfacets = totFacets;
    }

    std::cout << "Estimated that " << nfacets << " facets are illuminated by par.aperture" << std::endl;


    // --- MOVE ALL FACETS FROM HOST TO GPU ---
    // ----- this alloc is for all facets -----

    // facet coordinates
    float *d_Ffx, *d_Ffy, *d_Ffz;
    // facet normal
    float *d_Ffnx, *d_Ffny, *d_Ffnz;
    // facet tangents
    float *d_Ffux, *d_Ffuy, *d_Ffuz;
    float *d_Ffvx, *d_Ffvy, *d_Ffvz;

    // allocate
    CUDA_MALLOC((void**)&d_Ffx, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffy, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffz, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffnx, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffny, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffnz, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffux, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffuy, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffuz, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffvx, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffvy, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ffvz, totFacets * sizeof(float));

    // copy host -> device
    cudaMemcpy(d_Ffx, h_fx, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffy, h_fy, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffz, h_fz, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffnx, h_fnx, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffny, h_fny, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffnz, h_fnz, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffux, h_fux, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffuy, h_fuy, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffuz, h_fuz, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffvx, h_fvx, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffvy, h_fvy, totFacets * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ffvz, h_fvz, totFacets * sizeof(float), cudaMemcpyHostToDevice);

    // allocate incident rays
    float *d_FItd, *d_FIph, *d_FIth;
    CUDA_MALLOC((void**)&d_FItd, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_FIph, totFacets * sizeof(float));
    CUDA_MALLOC((void**)&d_FIth, totFacets * sizeof(float));

    // inclination from source array
    float *d_FSth;
    CUDA_MALLOC((void**)&d_FSth, totFacets * sizeof(float));
    cudaMemsetAsync(d_FSth, 0, totFacets * sizeof(float));

    // --- this alloc is for cropped facets ---

    // facet coordinates
    float *d_fx, *d_fy, *d_fz;
    // facet normal
    float *d_fnx, *d_fny, *d_fnz;
    // facet tangents
    float *d_fux, *d_fuy, *d_fuz;
    float *d_fvx, *d_fvy, *d_fvz;

    // allocate
    CUDA_MALLOC((void**)&d_fx, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fy, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fz, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fnx, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fny, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fnz, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fux, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fuy, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fuz, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fvx, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fvy, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_fvz, nfacets * sizeof(float));

    // allocate incident rays
    float *d_Itd, *d_Iph, *d_Ith;
    CUDA_MALLOC((void**)&d_Itd, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Iph, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Ith, nfacets * sizeof(float));
    cudaMemsetAsync(d_Iph, 0, nfacets * sizeof(float));
    cudaMemsetAsync(d_Ith, 0, nfacets * sizeof(float));

    // allocate refracted rays
    float* d_Rth; float* d_Rtd;
    CUDA_MALLOC((void**)&d_Rth, nfacets * sizeof(float));
    cudaMemsetAsync(d_Rth, 0, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Rtd, nfacets * sizeof(float));
    cudaMemsetAsync(d_Rtd, 0, nfacets * sizeof(float));

    // allocate refraction coefficients
    float* d_fRfrC;
    CUDA_MALLOC((void**)&d_fRfrC, nfacets * sizeof(float));
    cudaMemsetAsync(d_fRfrC, 0, nfacets * sizeof(float));

    // array for refraction travel distance to target
    float* d_fRfrSR;
    CUDA_MALLOC((void**)&d_fRfrSR, nfacets * sizeof(float));
    cudaMemsetAsync(d_fRfrSR, 0, nfacets * sizeof(float));

    // reflected energy for each facet (default 0)
    float* d_fReflE;
    CUDA_MALLOC((void**)&d_fReflE, nfacets * sizeof(float));
    cudaMemsetAsync(d_fReflE, 0, nfacets * sizeof(float));

    // refl signal array
    cuFloatComplex* d_refl_sig;
    CUDA_MALLOC((void**)&d_refl_sig, par.nr * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_refl_sig, 0, par.nr * sizeof(cuFloatComplex));

    // forced ray to target
    float *d_Ttd, *d_Tph, *d_Tth;
    CUDA_MALLOC((void**)&d_Ttd, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Tph, nfacets * sizeof(float));
    CUDA_MALLOC((void**)&d_Tth, nfacets * sizeof(float));

    // inclination relative to target normal
    float *d_TargetTh;
    CUDA_MALLOC((void**)&d_TargetTh, nfacets * sizeof(float));

    // inwards refracted weights
    float* d_fRefrEI;
    CUDA_MALLOC((void**)&d_fRefrEI, nfacets * sizeof(float));
    cudaMemsetAsync(d_fRefrEI, 0, nfacets * sizeof(float));

    // upward transmitted
    float* d_fRefrEO;
    CUDA_MALLOC((void**)&d_fRefrEO, nfacets * sizeof(float));
    cudaMemsetAsync(d_fRefrEO, 0, nfacets * sizeof(float));

    cuFloatComplex* d_refr_phasor;
    cuFloatComplex* d_refl_phasor;
    cuFloatComplex* d_phasorTrace;
    short* d_refr_rbs; short* d_refl_rbs;
    float* d_refl_chirp; float* d_refr_chirp;

    // reflected and refracted phasors & range bins
    const size_t twoFacetCount = static_cast<size_t>(2) * static_cast<size_t>(nfacets);
    CUDA_MALLOC((void**)&d_refr_phasor, twoFacetCount * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_refr_phasor, 0, twoFacetCount * sizeof(cuFloatComplex));

    CUDA_MALLOC((void**)&d_refr_rbs, twoFacetCount * sizeof(short));
    cudaMemsetAsync(d_refr_rbs, 0, twoFacetCount * sizeof(short));

    CUDA_MALLOC((void**)&d_refl_phasor, twoFacetCount * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_refl_phasor, 0, twoFacetCount * sizeof(cuFloatComplex));

    CUDA_MALLOC((void**)&d_refl_rbs, twoFacetCount * sizeof(short));
    cudaMemsetAsync(d_refl_rbs, 0, twoFacetCount * sizeof(short));

    // phasor trace
    CUDA_MALLOC((void**)&d_phasorTrace, par.nr * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_phasorTrace, 0, par.nr * sizeof(cuFloatComplex));

    // create streams for target parallelization
    const int Nstreams = 8;
    cudaStream_t streams[Nstreams];

    cuFloatComplex* d_PTtarg[Nstreams];
    cuFloatComplex* d_Ptarg[Nstreams];
    cuFloatComplex* d_Psour[Nstreams];
    cuFloatComplex* d_refr_temp[Nstreams];

    cuFloatComplex* d_signalPad[Nstreams];
    cuFloatComplex* d_kernelPad[Nstreams];

    cufftHandle plans[Nstreams];

    int nrPad = 2 * par.nr - 1;

    for (int s = 0; s < Nstreams; s++) {
        cudaStreamCreate(&streams[s]);

        CUDA_MALLOC(&d_PTtarg[s],    par.nr * sizeof(cuFloatComplex));
        CUDA_MALLOC(&d_Ptarg[s],      par.nr * sizeof(cuFloatComplex));
        CUDA_MALLOC(&d_Psour[s],      par.nr * sizeof(cuFloatComplex));
        CUDA_MALLOC(&d_refr_temp[s],  par.nr * sizeof(cuFloatComplex));

        CUDA_MALLOC(&d_signalPad[s], nrPad * sizeof(cuFloatComplex));
        CUDA_MALLOC(&d_kernelPad[s], nrPad * sizeof(cuFloatComplex));

        cufftPlan1d(&plans[s], nrPad, CUFFT_C2C, 1);
        cufftSetStream(plans[s], streams[s]);
    }


    // tmp for phasor trace
    cuFloatComplex* d_PTTmp;
    CUDA_MALLOC((void**)&d_PTTmp, par.nr * sizeof(cuFloatComplex));

    // tmp for surf phasor trace
    cuFloatComplex* d_PSurf;
    CUDA_MALLOC((void**)&d_PSurf, par.nr * sizeof(cuFloatComplex));

    // refracted signal
    cuFloatComplex* d_refr_sig;
    CUDA_MALLOC((void**)&d_refr_sig, par.nr * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_refr_sig, 0, par.nr * sizeof(cuFloatComplex));

    // joint signal
    cuFloatComplex* d_sig;
    CUDA_MALLOC((void**)&d_sig, par.nr * sizeof(cuFloatComplex));
    cudaMemsetAsync(d_sig, 0, par.nr * sizeof(cuFloatComplex));

    // --- ATTENUATION GEOMETRY SETUP ---

    int nAttenPrisms = 0;
    bool attenuationGeometry = false;
    if (par.atten_geom_path != "NONE") {
        attenuationGeometry = true;
    }
    
    // load file
    InputFile attenPrismFile(nullptr, &std::fclose);
    if (attenuationGeometry) {
        checkFileExists(par.atten_geom_path.c_str());
        attenPrismFile = openInputFile(par.atten_geom_path, "attenuation geometry file");
        nAttenPrisms = countInputRows(attenPrismFile.get(), "attenuation geometry file");
        std::cout << "Found " << nAttenPrisms << " attenuation prisms in " << par.atten_geom_path << std::endl;
    }

    // set up arrays on CPU
    float* alphas    = hostMalloc<float>(nAttenPrisms, "attenuation coefficients (CPU)");
    float* h_attXmin = hostMalloc<float>(nAttenPrisms, "attenuation X minimum (CPU)");
    float* h_attXmax = hostMalloc<float>(nAttenPrisms, "attenuation X maximum (CPU)");
    float* h_attYmin = hostMalloc<float>(nAttenPrisms, "attenuation Y minimum (CPU)");
    float* h_attYmax = hostMalloc<float>(nAttenPrisms, "attenuation Y maximum (CPU)");
    float* h_attZmin = hostMalloc<float>(nAttenPrisms, "attenuation Z minimum (CPU)");
    float* h_attZmax = hostMalloc<float>(nAttenPrisms, "attenuation Z maximum (CPU)");

    if (attenuationGeometry) {
        loadAttenPrismFile(attenPrismFile.get(), nAttenPrisms, alphas,
                           h_attXmin, h_attXmax, h_attYmin, h_attYmax,
                           h_attZmin, h_attZmax, par);
    }

    // move to GPU
    float *d_attXmin = nullptr, *d_attXmax = nullptr;
    float *d_attYmin = nullptr, *d_attYmax = nullptr;
    float *d_attZmin = nullptr, *d_attZmax = nullptr;
    float *d_alphas = nullptr;
    if (nAttenPrisms > 0) {
        CUDA_MALLOC(&d_attXmin, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_attXmax, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_attYmin, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_attYmax, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_attZmin, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_attZmax, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        CUDA_MALLOC(&d_alphas, static_cast<size_t>(nAttenPrisms) * sizeof(float));
        cudaMemcpy(d_attXmin, h_attXmin, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_attXmax, h_attXmax, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_attYmin, h_attYmin, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_attYmax, h_attYmax, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_attZmin, h_attZmin, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_attZmax, h_attZmax, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_alphas, alphas, static_cast<size_t>(nAttenPrisms) * sizeof(float), cudaMemcpyHostToDevice);
    }

    // print to make sure stuff actually moved onto gpu
    if (nAttenPrisms > 0) {
        std::cout << "Attenuation geometry prisms on GPU:" << std::endl;
    }
    for (int i=0; i<nAttenPrisms; i++) {
        std::cout << " Prism " << i << ": "
                  << "Xmin=" << h_attXmin[i] << ", Xmax=" << h_attXmax[i] << ", "
                  << "Ymin=" << h_attYmin[i] << ", Ymax=" << h_attYmax[i] << ", "
                  << "Zmin=" << h_attZmin[i] << ", Zmax=" << h_attZmax[i] << std::endl;
    }

    float snx, sny, snz;
    float  sx,  sy,  sz;
    // use a fixed source normal if no source file is provided
    if (!sourceFileProvided) {
        snx = 0; sny = 0; snz = 1 * par.source_normal_multiplier;
        std::cout << "Using fixed source normal: (" << snx << ", " << sny << ", " << snz << ")" << std::endl;
        sy = par.sy;
        sz = par.sz;
    }

    
    // load in rx window position file if it exists
    bool rxWindowPositionFileProvided = false;
    float* rx_window_pos = nullptr;
    
    // if the file exists, load it
    if (par.rxWindowPositionFile != "NONE") {

        rxWindowPositionFileProvided = true;

        // allocate memory
        rx_window_pos = hostMalloc<float>(par.ns, "Rx window position values");

        // load file
        const char* rxWindowPosFilename;
        rxWindowPosFilename = par.rxWindowPositionFile.c_str();
        std::cout << "Using rx window position file: " << rxWindowPosFilename << std::endl;
        checkFileExists(rxWindowPosFilename);
        InputFile rxWindowFile = openInputFile(rxWindowPosFilename, "Rx window position file");
        countInputRows(rxWindowFile.get(), "Rx window position file");
        loadRxWindowPositions(rxWindowFile.get(), par.ns, rx_window_pos);

    }
        
    float runtime = 0; // run time in seconds
    int blockSize = 256;

    cuFloatComplex* d_chirpComplex;
    CUDA_MALLOC(&d_chirpComplex, sizeof(cuFloatComplex) * par.nr);

    // --- GENERATE CHIRP ---
    // We need a chirp for both the surface and the subsurface. As the surface requires a full 
    // bandwidth chirp, where as the subsurface requires a half bandwidth chirp.

    int paddedNr = 2 * par.nr;
    CUDA_MALLOC((void**)&d_refl_chirp, paddedNr * sizeof(float));
    cudaMemsetAsync(d_refl_chirp, 0, paddedNr * sizeof(float));

    genTransmitSignal(d_refl_chirp, par, 0, 1);

    CUDA_MALLOC((void**)&d_refr_chirp, paddedNr * sizeof(float));
    cudaMemsetAsync(d_refr_chirp, 0, paddedNr * sizeof(float));

    genTransmitSignal(d_refr_chirp, par, 0, 2);

    // --- ENSEMBLE (COHERENT / INCOHERENT) SETUP ---
    // running moments over surface realizations, per range bin
    double2* d_sumE = nullptr;
    double*  d_sumP = nullptr;
    if (par.coh_inc_output) {
        std::cout << "Output: coherent (col 1) and incoherent (col 2) power from "
                  << nReal << " surface realizations" << std::endl;
        CUDA_MALLOC((void**)&d_sumE, par.nr * sizeof(double2));
        CUDA_MALLOC((void**)&d_sumP, par.nr * sizeof(double));
    }

    // Report final tracked host/device allocations after all persistent buffers
    // have been created. GPU-wide usage also includes CUDA context and library allocations.
    showMemAlloc();

    // copy surface realization r from host to the full-facet device arrays
    auto uploadFacets = [&](int r) {
        float* dst[12] = {d_Ffx, d_Ffy, d_Ffz, d_Ffnx, d_Ffny, d_Ffnz,
                          d_Ffux, d_Ffuy, d_Ffuz, d_Ffvx, d_Ffvy, d_Ffvz};
        for (int k = 0; k < 12; k++) {
            cudaMemcpy(dst[k], h_blk[r] + (size_t)k * totFacets,
                       totFacets * sizeof(float), cudaMemcpyHostToDevice);
        }
    };


    // Only wipe when doing a full overwrite run. A partial --start/--end run
    // must not delete traces outside its range; its own traces are simply overwritten.
    if (overwrite && startIdx == 0 && endIdx == par.ns - 1) {
        remove_s_txt_files(argv[4]);
    }
    int nSimulated = 0, nSkipped = 0;
    
    std::cout << "Number of range bins: " << par.nr << std::endl;

    // --- MAIN LOOP OVER SOURCES ---

    for (int is = startIdx; is <= endIdx; is++) {

        char nameBuf[32];
        snprintf(nameBuf, sizeof nameBuf, "s%06d.txt", is);
        const std::string outFile = outPath + "/" + nameBuf;

        // determine whether to skip the trace/source if it already exists
        if (!overwrite) {
            std::error_code ec;
            if (fs::is_regular_file(outFile, ec) && fs::file_size(outFile, ec) > 0) {
                nSkipped++;
                continue;
            }
        }
   
        // first clear phasor buffers
        cudaMemsetAsync(d_PSurf, 0, par.nr * sizeof(cuFloatComplex));

        // update par.rst
        if (rxWindowPositionFileProvided) {
            par.rst = rx_window_pos[is];
        }

        // update aperture if restricting to fresnel zone
        // set fresnel zone based on the center of the range window
        if (par.fresnel) {
            par.aperture = (180/3.141596238) * fresnelAngle(par.lam, par.rst + 0.5 * par.nr * par.dr);
	    }

        // update gains
        if (gainPatternProvided) {
            par.Grefl_lin = powf(10.0f, h_gRefl[is]/10.0f);
            par.Grefr_lin = powf(10.0f, h_gRefr[is]/10.0f);
        }

        // if the source file is not provided, use linear solution
        if (!sourceFileProvided) {
            sx = par.sx0 + is * par.sdx;
        } else {
            sx  = h_sx[is];
            sy  = h_sy[is];
            sz  = h_sz[is];
            snx = h_snx[is] * par.source_normal_multiplier;
            sny = h_sny[is] * par.source_normal_multiplier;
            snz = h_snz[is] * par.source_normal_multiplier;
        }

        startTimer();

        // --- LOOP OVER SURFACE REALIZATIONS ---
        // (a single pass using the already-uploaded surface unless coh_inc_output is set)
        if (par.coh_inc_output) {
            cudaMemset(d_sumE, 0, par.nr * sizeof(double2));
            cudaMemset(d_sumP, 0, par.nr * sizeof(double));
        }
        int nUsed = 0;
        const int nLoop = par.coh_inc_output ? nReal : 1;
        for (int ireal = 0; ireal < nLoop; ireal++) {
        if (par.coh_inc_output) uploadFacets(ireal);

        // --- CLEAR PER-SOURCE ACCUMULATION BUFFERS ---
        // refl_sig and refr_sig are accumulated into with atomicAdd inside
        // the kernels. They must be cleared before each source so traces do
        // not accumulate across iterations.
        cudaMemset(d_refl_sig, 0, par.nr * sizeof(cuFloatComplex));
        cudaMemset(d_refr_sig, 0, par.nr * sizeof(cuFloatComplex));
        // d_sig is fully overwritten by combineRadarSignals, so clearing it is
        // optional; this is left out for slightly better performance.

        
        // --- GET INCLINATION OF EACH RAY RELATIVE TO SOURCE ---
        // compute incident rays for the full facet set (totFacets)
        int numBlocksAll = (totFacets + blockSize - 1) / blockSize;
        compSourceInclination<<<numBlocksAll, blockSize>>>(sx, sy, sz,
                            d_Ffx, d_Ffy, d_Ffz,
                            snx, sny, snz,
                            d_FItd, d_FSth, totFacets);
        checkCUDAError("compSourceInclination kernel");

        // --- CROP TO ILLUMINATED ---
        // crop full facet arrays into the per-source cropped arrays and get
        // the number of valid (illuminated) facets returned by the function
        int valid_facets = cropByAperture(totFacets, nfacets, par.aperture, d_FSth,
                                        d_Ffx,  d_Ffy,  d_Ffz,
                                        d_Ffnx, d_Ffny, d_Ffnz,
                                        d_Ffux, d_Ffuy, d_Ffuz,
                                        d_Ffvx, d_Ffvy, d_Ffvz,
                                        d_FItd,
                                        d_fx,   d_fy,   d_fz,
                                        d_fnx,  d_fny,  d_fnz,
                                        d_fux,  d_fuy,  d_fuz,
                                        d_fvx,  d_fvy,  d_fvz,
                                        d_Itd);
        checkCUDAError("cropByAperture process");
        cudaDeviceSynchronize();
        
        // If no facets are illuminated, skip per-facet kernels to avoid
        // operating on uninitialised memory which can produce NaNs.
        if (valid_facets == 0) {
            printf("\rNo illuminated facets for source %d, skipping.", is);
	    continue;
        }

        if (valid_facets > nfacets) {
            std::cout << "ERROR: valid_facets > nfacets. CHECK FACET SIZE OR ESTIMATE BUFFER!!" << std::endl;
        }

        int numBlocks = (nfacets + blockSize - 1) / blockSize;

        // --- COMP INCIDENT RAYS ---
        compIncidentRays<<<numBlocks, blockSize>>>(sx, sy, sz,
                            d_fx,  d_fy,   d_fz,
                            d_fnx, d_fny, d_fnz,
                            d_fux, d_fuy, d_fuz,
                            d_fvx, d_fvy, d_fvz,
                            d_Itd, d_Iph, d_Ith,
                            valid_facets);
        checkCUDAError("compIncidentRays kernel");
        cudaDeviceSynchronize();
        

        // --- COMP REFRACTED RAYS ---
                
        compRefractedRays<<<numBlocks, blockSize>>>(d_Ith, d_Iph, 
                                                    d_Rth, 
                                                    d_fx, d_fy, d_fz,
                                                    par.eps_1, par.eps_2, valid_facets);
        checkCUDAError("compRefractedRays kernel");

        
        // --- COMP REFLECTED ENERGY ---

        compReflectedEnergy<<<numBlocks, blockSize>>>(d_Itd, d_Ith, d_Iph,
                                                    d_fReflE, d_Rth, d_fRfrC,
                                                    par, valid_facets);
        checkCUDAError("compReflectedEnergy kernel");

        surfacePT<<<numBlocks, blockSize>>>(d_refl_phasor, d_refl_rbs, d_Ith, d_Iph, d_Itd,
                                            d_fReflE, par, valid_facets);
        cudaDeviceSynchronize();
        checkCUDAError("surfacePT kernel");
        genPhasorTrace(d_PSurf, d_refl_rbs, d_refl_phasor, 2 * valid_facets, par.nr);
        checkCUDAError("genPhasorTrace Reflected process");

        // if debug, write out surface phasor
        if (par.debug_surface) {
            debugSaveSignal(argv[4], "Psurf", is, 0, d_PSurf, par.nr, 0);
        }

        if (par.disable_surface) {
            cudaMemsetAsync(d_PSurf, 0, par.nr * sizeof(cuFloatComplex));
        }
        checkCUDAError("reflected signal squareComplex Kernel");

        // convolve with range compressed chirp
        convolvePhasorChirpLinear(d_PSurf, d_refl_chirp, d_refl_sig, par.nr, par, argv, is, 0);
        checkCUDAError("convolvePhasorChirpLinear Reflected process");

        if (ntargets > 0) {

            // limit targets to just within aperture
            int tarBlocks = (ntargets + blockSize - 1) / blockSize;
            findTargetsInAperture<<<tarBlocks, blockSize>>>(d_tx, d_ty, d_tz,
                                                            sx, sy, sz,
                                                            snx, sny, snz,
                                                            d_tInApt, par.aperture, ntargets);
            checkCUDAError("findTargetsInAperture kernel");

            // copy target mask to host
            cudaMemcpy(h_tInApt, d_tInApt, ntargets * sizeof(bool), cudaMemcpyDeviceToHost);

        }

        for (int it = 0; it < ntargets; it++) {
            if (!h_tInApt[it]) continue;

            int s = it % Nstreams;
            cudaStream_t st = streams[s];

            cudaMemsetAsync(d_PTtarg[s],   0, par.nr * sizeof(cuFloatComplex), st);
            cudaMemsetAsync(d_Ptarg[s],    0, par.nr * sizeof(cuFloatComplex), st);
            cudaMemsetAsync(d_Psour[s],    0, par.nr * sizeof(cuFloatComplex), st);
            cudaMemsetAsync(d_refr_temp[s],0, par.nr * sizeof(cuFloatComplex), st);

            compTargetRays<<<numBlocks, blockSize, 0, st>>>(h_tx[it], h_ty[it], h_tz[it],
                                                            h_tnx[it], h_tny[it], h_tnz[it],
                                                            d_fx, d_fy, d_fz,
                                                            d_fnx, d_fny, d_fnz,
                                                            d_fux, d_fuy, d_fuz,
                                                            d_fvx, d_fvy, d_fvz,
                                                            d_Ttd, d_Tph, d_Tth,
                                                            d_TargetTh,
                                                            valid_facets,
                                                            d_attXmin, d_attXmax,
                                                            d_attYmin, d_attYmax,
                                                            d_attZmin, d_attZmax,
                                                            d_alphas, par.alpha2, nAttenPrisms,
                                                            d_fRefrEI, d_fRefrEO);

            compRefrEnergyIn<<<numBlocks, blockSize, 0, st>>>(d_Rth, d_Itd, d_Iph,
                                                            d_Ttd, d_Tth, d_Tph, d_fRfrC,
                                                            d_fRefrEI, d_fRfrSR,
                                                            par, valid_facets);

            accumulateTarget<<<numBlocks, blockSize, 0, st>>>(d_refr_phasor, d_refr_rbs,
                                                            d_Ith, d_Iph, d_Itd,
                                                            d_Tth, d_Tph, d_Ttd, d_Rth,
                                                            d_TargetTh, d_fRefrEI, d_fRfrSR,
                                                            d_fx, d_fy, d_fz,
                                                            par, valid_facets);

            genPhasorTraceAsync(d_PTtarg[s], d_refr_rbs, d_refr_phasor,
                                2 * valid_facets, par.nr, st);

            convolvePhasorChirpLinearAsync(d_PTtarg[s], d_refr_chirp, d_Ptarg[s],
                                        par.nr, par, argv, is, it, st);

            compRefrEnergyOut<<<numBlocks, blockSize, 0, st>>>(d_Itd, d_Iph,
                                                            d_Ttd, d_Tth, d_Tph,
                                                            d_fRefrEO, d_fRfrC,
                                                            par, valid_facets);

            radiateTarget<<<numBlocks, blockSize, 0, st>>>(d_refr_phasor, d_refr_rbs,
                                                        d_Ith, d_Iph, d_Itd,
                                                        d_Tth, d_Tph, d_Ttd, d_Rth,
                                                        d_TargetTh, d_fRefrEO, d_fRfrSR,
                                                        par, valid_facets);

            genPhasorTraceAsync(d_Psour[s], d_refr_rbs, d_refr_phasor,
                                2 * valid_facets, par.nr, st);

            convolveComplexAsync(d_Psour[s], d_Ptarg[s], d_refr_temp[s],
                                d_signalPad[s], d_kernelPad[s],
                                plans[s], par, st);

            addComplexArrays<<<(par.nr + blockSize - 1) / blockSize, blockSize, 0, st>>>(
                d_refr_sig, d_refr_temp[s], par.nr);
        }

        for (int s = 0; s < Nstreams; s++) {
            cudaStreamSynchronize(streams[s]);
        }


        
        // --- ACCUMULATE THIS REALIZATION ---
        if (par.coh_inc_output) {
            accumEnsemble<<<(par.nr + blockSize - 1) / blockSize, blockSize>>>(d_refl_sig, d_refr_sig,
                                                                               d_sumE, d_sumP, par.nr);
            checkCUDAError("accumEnsemble kernel");
            cudaDeviceSynchronize();
        }
        nUsed++;
        } // end loop over surface realizations

        // nothing illuminated for this source: skip it (as before)
        if (nUsed == 0) continue;

        // --- COMBINE INTO OUTPUT SIGNAL AND EXPORT ---
        if (par.coh_inc_output) {
            // d_sig = (P_coherent, P_incoherent); written by saveSignalToFile as two columns
            finalizeCohInc<<<(par.nr + blockSize - 1) / blockSize, blockSize>>>(d_sumE, d_sumP, d_sig, par.nr, nUsed);
        } else {
            combineRadarSignals<<<(par.nr + blockSize - 1) / blockSize, blockSize>>>(d_refl_sig, d_refr_sig, d_sig, par.nr);
        }
        checkCUDAError("combineRadarSignals kernel");

        // Wait for the GPU to finish
        cudaDeviceSynchronize();

        // write as a .tmp file, then rename so that way there is never a half-written .txt file
        const std::string tmpFile = outFile + ".tmp";
        saveSignalToFile(tmpFile.c_str(), d_sig, par.nr);
        std::error_code ec;
        fs::rename(tmpFile, outFile, ec);   // atomic: a killed run never leaves a half-written s??????.txt
        if (ec) throw std::system_error(ec, "Could not rename temporary output '" + tmpFile + "' to '" + outFile + "'");
        nSimulated++;

        // overwrite progress printed to terminal
        runtime += reportTimeNum();
        float time_remain = (endIdx - is) * ((runtime * 1e-3f) / nSimulated);
        int min_remain = time_remain / 60;
        float sec_remain = time_remain - min_remain * 60;
        printf("\rCompleted source %d (range %d-%d) in %5.1f ms. Remaining: %d min %.1f sec         ",
               is, startIdx, endIdx, reportTimeNum(), min_remain, sec_remain);
        fflush(stdout);

    }

    // Program-level timer: end and report summary
    gettimeofday(&prog_t2, 0);
    float total_ms = (prog_t2.tv_sec - prog_t1.tv_sec) * 1e3f + (prog_t2.tv_usec - prog_t1.tv_usec) * 1e-3f;
    float total_s = total_ms / 1e3f;
    float total_min = total_s / 60.0f;
    std::cout << std::endl;
    std::cout << "=== Run summary ===" << std::endl;
    std::cout << "Simulated " << nSimulated << " sources, skipped " << nSkipped << " existing, range " << startIdx << "-" << endIdx << std::endl;
    std::cout << "Total runtime: " << (int)total_min << " min " << (int)(total_s - (int)total_min * 60) << " seconds " << (int)(total_ms - ((int)total_s)*1e3f) << " milliseconds" << std::endl;
    if (par.ns > 0) {
        float per_source_ms = total_ms / (float)par.ns;
        float per_source_s = per_source_ms / 1e3f;
        std::cout << "Time per source (trace): " << per_source_ms << " ms (" << per_source_s << " s)" << std::endl;
        float traces_per_sec = ((float)par.ns) / total_s;
        std::cout << "Throughput: " << traces_per_sec << " traces/sec" << std::endl;
    } else {
        std::cout << "No sources (par.ns == 0), cannot compute per-source statistics." << std::endl;
    }
    
    cudaFree(d_Ffx); cudaFree(d_Ffy); cudaFree(d_Ffz);
    cudaFree(d_Ffnx); cudaFree(d_Ffny); cudaFree(d_Ffnz);
    cudaFree(d_Ffux); cudaFree(d_Ffuy); cudaFree(d_Ffuz);
    cudaFree(d_Ffvx); cudaFree(d_Ffvy); cudaFree(d_Ffvz);
    cudaFree(d_FItd); cudaFree(d_FIph); cudaFree(d_FIth);
    cudaFree(d_fx); cudaFree(d_fy); cudaFree(d_fz);
    cudaFree(d_fnx); cudaFree(d_fny); cudaFree(d_fnz);
    cudaFree(d_fux); cudaFree(d_fuy); cudaFree(d_fuz);
    cudaFree(d_fvx); cudaFree(d_fvy); cudaFree(d_fvz);
    cudaFree(d_Itd); cudaFree(d_Iph); cudaFree(d_Ith);
    cudaFree(d_Rth); cudaFree(d_Rtd);
    cudaFree(d_fRfrC);
    cudaFree(d_fRfrSR);
    cudaFree(d_fReflE);
    cudaFree(d_refl_sig);
    cudaFree(d_Ttd); cudaFree(d_Tph); cudaFree(d_Tth);
    cudaFree(d_TargetTh);
    cudaFree(d_fRefrEI);
    cudaFree(d_fRefrEO);
    cudaFree(d_refr_sig);
    cudaFree(d_sig);

    // Additional persistent buffers (including target, chirp, and attenuation data).
    cudaFree(d_tx); cudaFree(d_ty); cudaFree(d_tz); cudaFree(d_tInApt);
    cudaFree(d_refr_phasor); cudaFree(d_refr_rbs);
    cudaFree(d_refl_phasor); cudaFree(d_refl_rbs);
    cudaFree(d_phasorTrace);
    cudaFree(d_PTTmp); cudaFree(d_PSurf);
    cudaFree(d_chirpComplex);
    cudaFree(d_refl_chirp); cudaFree(d_refr_chirp);
    cudaFree(d_attXmin); cudaFree(d_attXmax);
    cudaFree(d_attYmin); cudaFree(d_attYmax);
    cudaFree(d_attZmin); cudaFree(d_attZmax); cudaFree(d_alphas);

    // These are arrays of independent device allocations, not one device block.
    for (int s = 0; s < Nstreams; ++s) {
        cudaFree(d_PTtarg[s]);
        cudaFree(d_Ptarg[s]);
        cudaFree(d_Psour[s]);
        cudaFree(d_refr_temp[s]);
        cudaFree(d_signalPad[s]);
        cudaFree(d_kernelPad[s]);
        cufftDestroy(plans[s]);
        cudaStreamDestroy(streams[s]);
    }

    if (par.coh_inc_output) { cudaFree(d_sumE); cudaFree(d_sumP); }

    return SIM_OK;
    } catch (const std::ios_base::failure& err) {
        std::cerr << "input file error: " << err.what() << std::endl;
        return SIM_ERR_NO_INPUT;
    } catch (const std::system_error& err) {
        std::cerr << "I/O error: " << err.what() << std::endl;
        return SIM_ERR_IO;
    } catch (const CudaAllocationError& err) {
        std::cerr << "CUDA allocation error: " << err.what() << std::endl;
        return SIM_ERR_RUNTIME;
    } catch (const HostAllocationError& err) {
        std::cerr << "CPU allocation error: " << err.what() << std::endl;
        return SIM_ERR_RUNTIME;
    } catch (const std::bad_alloc& err) {
        std::cerr << "host memory allocation error: " << err.what() << std::endl;
        return SIM_ERR_RUNTIME;
    } catch (const std::exception& err) {
        std::cerr << "error: " << err.what() << std::endl;
        return SIM_ERR_DATA;
    }
}
