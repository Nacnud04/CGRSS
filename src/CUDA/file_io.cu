/******************************************************************************
 * File:        file_io.cu
 * Author:      Duncan Byrne
 * Institution: Univeristy of Colorado Boulder
 * Department:  Aerospace Engineering Sciences
 * Email:       duncan.byrne@colorado.edu
 * Date:        2025-11-07
 *
 * Description:
 *    File providing functions to read simulation parameters from JSON and load facets
 *
 * Contents:
 *    - SimulationParameters struct: Holds all simulation parameters
 *    - parseSimulationParameters: Reads parameters from a JSON file
 *    - saveSignalToFile: saves a complex signal from device to a text file
 *    - loadFacetFile: loads facet data from a text file into host arrays
 *    - checkFileExists: checks if a file exists. if not throws an exception
 *    - checkDirectoryExists: checks if a directory exists and isnt a file
 *
 * Usage:
 *    #include "file_io.cu"
 * 
 * Notes:
 *
 ******************************************************************************/

#include "file_io.cuh"

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <system_error>
#include <vector>
#include <stdexcept>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>

using json = nlohmann::json;

__host__ SimulationParameters parseSimulationParameters(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::ios_base::failure("Could not open JSON file: " + filename);
    }

    json j;
    try {
        file >> j;
    } catch (const json::exception& e) {
        throw std::runtime_error("Invalid JSON in '" + filename + "': " + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error("Invalid parameter file '" + filename + "': the JSON root must be an object.");
    }

    SimulationParameters params;

    // Common validation helper. Apply it before values enter derived calculations.
    auto requireFinite = [](float value, const char* name) {
        if (!std::isfinite(value)) {
            throw std::runtime_error(std::string("Invalid parameter '") + name + "': value must be finite.");
        }
    };

    // load source geometry
    params.source_path_file = j.value("source_path_file", std::string("NONE"));

    if (params.source_path_file == "NONE") {
        std::cout << "No source geometry file found, using linear source spacing along x." << std::endl;
        params.sy = j["sy"];
        params.sz = j["sz"];
        params.sx0 = j["sx0"];
        params.sdx = j["sdx"];
        params.ns  = j["ns"];
        if (params.ns <= 0) throw std::runtime_error("Invalid parameter 'ns': must be greater than zero when no source file is supplied.");
        requireFinite(params.sx0, "sx0");
        requireFinite(params.sdx, "sdx");
        requireFinite(params.sy, "sy");
        requireFinite(params.sz, "sz");
    }

    // multiplier to source normal vector (if exists)
    params.source_normal_multiplier = j.value("source_normal_multiplier", 1.0f);
    if (!std::isfinite(params.source_normal_multiplier))
        throw std::runtime_error("Invalid parameter 'source_normal_multiplier': value must be finite.");

    // source altitude (used for facet memory allocation)
    params.altitude = j.value("altitude", 0.0f);
    if (!std::isfinite(params.altitude) || params.altitude < 0.0f)
        throw std::runtime_error("Invalid parameter 'altitude': must be finite and non-negative.");

    // source function params
    params.f0 = j["frequency"];
    params.B = j["bandwidth"];
    params.P = j["power"];
    params.aperture = j["aperture"];

    requireFinite(params.f0, "frequency");
    requireFinite(params.B, "bandwidth");
    requireFinite(params.P, "power");
    requireFinite(params.aperture, "aperture");
    if (params.f0 <= 0.0f) throw std::runtime_error("Invalid parameter 'frequency': must be greater than zero.");
    if (params.B <= 0.0f) throw std::runtime_error("Invalid parameter 'bandwidth': must be greater than zero.");
    if (params.P < 0.0f) throw std::runtime_error("Invalid parameter 'power': must be non-negative.");
    if (params.aperture <= 0.0f) throw std::runtime_error("Invalid parameter 'aperture': must be greater than zero.");

    // load gain
    // first check for gain pattern file
    params.gainFile = j.value("gain_pattern_file", std::string("NONE"));
    if (params.gainFile == "NONE") {
        params.Grefr = j["subsurface_gain"];
        params.Grefl = j["surface_gain"];
    } else {
        std::cout << "Gain pattern file found: " << params.gainFile << std::endl;
        // Per-source gains are loaded later; initialize these scalar fallbacks.
        params.Grefr = 0.0f;
        params.Grefl = 0.0f;
    }

    // compute the range resolution from bandwidth
    params.rng_res = params.c / params.B;

    params.lam = params.c / params.f0;
    params.k = 2 * params.pi / params.lam;
    if (params.gainFile == "NONE") {
        requireFinite(params.Grefr, "subsurface_gain");
        requireFinite(params.Grefl, "surface_gain");
    }
    params.Grefr_lin = pow(10, params.Grefr / 10.f);
    params.Grefl_lin = pow(10, params.Grefl / 10.f);
    if (!std::isfinite(params.lam) || !std::isfinite(params.k) ||
        !std::isfinite(params.rng_res) || !std::isfinite(params.Grefr_lin) ||
        !std::isfinite(params.Grefl_lin))
        throw std::runtime_error("Invalid simulation parameters: derived frequency, wavelength, range resolution, or gain is not finite.");

    // print frequency and wavelength
    std::cout << "Frequency: " << params.f0 / 1e6 << " MHz, Wavelength: " << params.lam << " m" << std::endl;

    params.rms_h = j["rms_height"];
    params.buff = j["buff"];

    params.eps_1 = j["eps_1"];
    params.eps_2 = j["eps_2"];
    params.sig_1 = j["sig_1"];
    params.sig_2 = j["sig_2"];

    requireFinite(params.rms_h, "rms_height");
    requireFinite(params.buff, "buff");
    requireFinite(params.eps_1, "eps_1");
    requireFinite(params.eps_2, "eps_2");
    requireFinite(params.sig_1, "sig_1");
    requireFinite(params.sig_2, "sig_2");
    if (params.rms_h < 0.0f) throw std::runtime_error("Invalid parameter 'rms_height': must be non-negative.");
    if (params.buff < 0.0f) throw std::runtime_error("Invalid parameter 'buff': must be non-negative.");
    if (params.eps_1 <= 0.0f || params.eps_2 <= 0.0f)
        throw std::runtime_error("Invalid parameters 'eps_1' and 'eps_2': relative permittivity must be greater than zero.");
    if (params.sig_1 < 0.0f || params.sig_2 < 0.0f)
        throw std::runtime_error("Invalid parameters 'sig_1' and 'sig_2': conductivity must be non-negative.");
    params.ks = params.k * params.rms_h;

    params.c_1 = params.c / sqrt(params.eps_1);
    params.c_2 = params.c / sqrt(params.eps_2);
    params.nu_1 = params.nu0 / sqrt(params.eps_1);
    params.nu_2 = params.nu0 / sqrt(params.eps_2);

    //print speeds
    std::cout << "Speed in medium 1: " << params.c_1 << " m/s" << std::endl;
    std::cout << "Speed in medium 2: " << params.c_2 << " m/s" << std::endl;

    float eps_pp = params.sig_1 / (2 * 3.14159 * params.f0 * params.eps_0);
    float alpha   = sqrt(1 + (eps_pp/params.eps_1)*(eps_pp/params.eps_1)) - 1;
          alpha   = sqrt(0.5 * params.eps_1 * alpha);
          alpha   = (alpha * 2 * 3.14159) / params.lam;
    params.alpha1  = alpha;

    eps_pp = params.sig_2 / (2 * 3.14159 * params.f0 * params.eps_0);
    alpha   = sqrt(1 + (eps_pp/params.eps_2)*(eps_pp/params.eps_2)) - 1;
    alpha   = sqrt(0.5 * params.eps_2 * alpha);
    alpha   = (alpha * 2 * 3.14159) / params.lam;
    params.alpha2  = alpha;
    if (!std::isfinite(params.c_1) || !std::isfinite(params.c_2) ||
        !std::isfinite(params.nu_1) || !std::isfinite(params.nu_2) ||
        !std::isfinite(params.alpha1) || !std::isfinite(params.alpha2))
        throw std::runtime_error("Invalid material parameters: derived wave speeds or attenuation are not finite.");

    params.smpl = j["rx_sample_rate"];
    const float rxWindowM = j["rx_window_m"];
    requireFinite(params.smpl, "rx_sample_rate");
    requireFinite(rxWindowM, "rx_window_m");
    if (params.smpl <= 0.0f)
        throw std::runtime_error("Invalid parameter 'rx_sample_rate': must be greater than zero.");
    if (rxWindowM <= 0.0f)
        throw std::runtime_error("Invalid parameter 'rx_window_m': must be greater than zero.");

    params.rxWindowPositionFile = j.value("rx_window_position_file", std::string("NONE"));

    const double nrExact = (static_cast<double>(rxWindowM) / 299792480.0) * params.smpl;
    if (!std::isfinite(nrExact) || nrExact < 1.0 || nrExact > static_cast<double>(std::numeric_limits<int>::max() / 2))
        throw std::runtime_error("Invalid parameters 'rx_window_m' and 'rx_sample_rate': calculated sample count is outside the supported range (must also permit 2*nr padding).");
    params.nr  = static_cast<decltype(params.nr)>(nrExact);
    if (params.nr < 1)
        throw std::runtime_error("Invalid parameters 'rx_window_m' and 'rx_sample_rate': calculated sample count is zero.");
    params.dr  = rxWindowM / static_cast<float>(params.nr);
    params.dt  = params.dr / 299792458.0f;
    if (!std::isfinite(params.dr) || !std::isfinite(params.dt) || !std::isfinite(params.ks))
        throw std::runtime_error("Invalid simulation parameters: derived range/time spacing or roughness parameter is not finite.");

    if (params.rxWindowPositionFile == "NONE") {
        std::cout << "No Rx window position file found, using static offset." << std::endl;
        params.rst = float(j["rx_window_offset_m"]);
        requireFinite(params.rst, "rx_window_offset_m");
        const float rxWindowEnd = params.rst + rxWindowM;
        requireFinite(rxWindowEnd, "rx_window_offset_m + rx_window_m");
        std::cout << "Sampling window: " << params.rst << " to " << rxWindowEnd << " m, ";
    } else {
        std::cout << "Using Rx window position file: " << params.rxWindowPositionFile << std::endl;
        params.rst = 0.0f; // overriden by positions in file later
    }

    // report sampling window
    std::cout << params.nr << " samples at " << params.smpl << " Hz" << std::endl;

    // load facet params
    params.fs = j["fs"];
    requireFinite(params.fs, "fs");
    if (params.fs <= 0.0f) throw std::runtime_error("Invalid parameter 'fs': must be greater than zero.");
    std::cout << "Facet size: " << params.fs << std::endl;

    // target reradiation function
    params.target_size = j.value("target_size", params.fs);
    requireFinite(params.target_size, "target_size");
    if (params.target_size <= 0.0f) throw std::runtime_error("Invalid parameter 'target_size': must be greater than zero.");
    params.rerad_funct = j["rerad_funct"];

    // attenuation geometry file
    params.atten_geom_path = j.value("attenuation_geometry_file", std::string("NONE"));

    // parse roughness model
    std::string model = j.value("roughness_model", std::string("simple_backscatter"));
    if (model == "specular") {
        params.roughness_model = SPECULAR;
    } else if (model == "coherent_specular") {
        params.roughness_model = COHERENT_SPECULAR;
    } else if (model == "simple_backscatter") {
        params.roughness_model = SIMPLE_BACKSCATTER;
    } else {
        throw std::runtime_error("Unknown roughness_model: " + model);
    }

    // parse windowing types
    std::string window = j.value("chirp_window", std::string("none"));
    if (window == "none") {
        params.window = NO_WINDOW;
    } else if (window == "blackman") {
        params.window = BLACKMAN_WINDOW;
    } else if (window == "blackman_exact") {
        params.window = BLACKMAN_EXACT_WINDOW;
    } else if (window == "nuttall") {
        params.window = NUTTALL_WINDOW;
    } else if (window == "blackman_nuttall") {
        params.window = BLACKMAN_NUTTALL_WINDOW;
    } else {
        throw std::runtime_error("Unknown chirp windowing type: " + window);
    }

    // processing parameters
    params.convolution = j["convolution"];
    params.convolution_linear = j["convolution_linear"];
    params.specular = j["specular"];
    params.lossless = j["lossless"];
    params.incoherent = j.value("incoherent", false);
    params.disable_surface = j.value("disable_surface", false);
    params.fresnel = j.value("fresnel", false); // restrict processing domain to fresnel zone?

    // enable split of output into a coherent and incoherent power
    params.coh_inc_output = j.value("coherent_incoherent_output", false); // write [P_coh P_inc] instead of [Re Im]

    // debug parameters
    params.debug_surface = j.value("debug_surface", false);

    // report on depricated/removed parameters
    if (params.specular) {
        std::cout << "WARNING: Specular processing has been removed. Setting specular to false." << std::endl;
        params.specular = false;
    }
    
    return params;
}


__host__ void checkFileExists(const char* filename)
{
    struct stat sb;

    if (stat(filename, &sb) != 0) {
        throw std::ios_base::failure(std::string("File not found or inaccessible: ") + filename);
    }

    if (!S_ISREG(sb.st_mode)) {
        throw std::ios_base::failure(std::string("Not a regular input file: ") + filename);
    }
}


__host__ void checkDirectoryExists(const char* path)
{
    struct stat sb;

    if (stat(path, &sb) != 0) {
        throw std::invalid_argument(
            std::string("Directory not found: ") + path
        );
    }

    if (!S_ISDIR(sb.st_mode)) {
        throw std::invalid_argument(
            std::string("Path is not a directory: ") + path
        );
    }
}


__host__ void saveSignalToFile(const char* filename, cuFloatComplex* d_sig, int nr) {
    if (filename == nullptr || d_sig == nullptr || nr <= 0)
        throw std::invalid_argument("saveSignalToFile: filename, device signal, and positive sample count are required.");

    const size_t bytes = static_cast<size_t>(nr) * sizeof(cuFloatComplex);
    std::unique_ptr<cuFloatComplex, decltype(&std::free)> h_sig(
        static_cast<cuFloatComplex*>(std::malloc(bytes)), &std::free);
    if (!h_sig) throw std::bad_alloc();

    cudaError_t status = cudaMemcpy(h_sig.get(), d_sig, bytes, cudaMemcpyDeviceToHost);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("saveSignalToFile: cudaMemcpy failed: ") + cudaGetErrorString(status));

    errno = 0;
    std::unique_ptr<FILE, decltype(&std::fclose)> out(std::fopen(filename, "w"), &std::fclose);
    if (!out)
        throw std::system_error(errno, std::generic_category(), std::string("Could not open output file '") + filename + "'");

    for (int i = 0; i < nr; ++i) {
        errno = 0;
        if (std::fprintf(out.get(), "%e %e\n", cuCrealf(h_sig.get()[i]), cuCimagf(h_sig.get()[i])) < 0) {
            const int writeErr = errno ? errno : EIO;
            throw std::system_error(writeErr, std::generic_category(),
                                    std::string("Failed while writing output file '") + filename + "'");
        }
    }
    errno = 0;
    if (std::fclose(out.release()) != 0) {
        const int closeErr = errno ? errno : EIO;
        throw std::system_error(closeErr, std::generic_category(),
                                std::string("Failed to close output file '") + filename + "'");
    }
}

__host__ void saveFloatsToFile(const char* filename, float* d_sig, int nr) {
    if (filename == nullptr || d_sig == nullptr || nr <= 0)
        throw std::invalid_argument("saveFloatsToFile: filename, device signal, and positive sample count are required.");

    const size_t bytes = static_cast<size_t>(nr) * sizeof(float);
    std::unique_ptr<float, decltype(&std::free)> h_sig(
        static_cast<float*>(std::malloc(bytes)), &std::free);
    if (!h_sig) throw std::bad_alloc();

    cudaError_t status = cudaMemcpy(h_sig.get(), d_sig, bytes, cudaMemcpyDeviceToHost);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("saveFloatsToFile: cudaMemcpy failed: ") + cudaGetErrorString(status));

    errno = 0;
    std::unique_ptr<FILE, decltype(&std::fclose)> out(std::fopen(filename, "w"), &std::fclose);
    if (!out)
        throw std::system_error(errno, std::generic_category(), std::string("Could not open output file '") + filename + "'");

    for (int i = 0; i < nr; ++i) {
        errno = 0;
        if (std::fprintf(out.get(), "%e\n", h_sig.get()[i]) < 0) {
            const int writeErr = errno ? errno : EIO;
            throw std::system_error(writeErr, std::generic_category(),
                                    std::string("Failed while writing output file '") + filename + "'");
        }
    }
    errno = 0;
    if (std::fclose(out.release()) != 0) {
        const int closeErr = errno ? errno : EIO;
        throw std::system_error(closeErr, std::generic_category(),
                                std::string("Failed to close output file '") + filename + "'");
    }
}

#define BUF_SIZE 4096

namespace {

std::string trimCopy(const std::string& input) {
    const size_t first = input.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos) return std::string();
    const size_t last = input.find_last_not_of(" \t\r\n\f\v");
    return input.substr(first, last - first + 1);
}

bool isBlankLine(const char* line) {
    if (line == nullptr) return true;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(line); *p; ++p) {
        if (!std::isspace(*p)) return false;
    }
    return true;
}

std::vector<std::string> splitFields(const std::string& line, const char* delimiters) {
    std::vector<std::string> fields;
    size_t begin = 0;
    for (size_t i = 0; i <= line.size(); ++i) {
        const bool atEnd = (i == line.size());
        const bool isDelimiter = !atEnd && std::strchr(delimiters, line[i]) != nullptr;
        if (atEnd || isDelimiter) {
            fields.push_back(trimCopy(line.substr(begin, i - begin)));
            begin = i + 1;
        }
    }
    return fields;
}

float parseFiniteFloat(const std::string& token, const char* fileType, int lineNumber, int column) {
    if (token.empty()) {
        std::ostringstream message;
        message << fileType << " line " << lineNumber << ": empty value in column " << column;
        throw std::runtime_error(message.str());
    }
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(token.c_str(), &end);
    if (errno == ERANGE || end == token.c_str() || end == nullptr || *end != '\0' || !std::isfinite(value)) {
        std::ostringstream message;
        message << fileType << " line " << lineNumber << ": invalid finite numeric value '" << token
                << "' in column " << column;
        throw std::runtime_error(message.str());
    }
    return value;
}

unsigned char parseTargetType(const std::string& token, int lineNumber) {
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(token.c_str(), &end, 10);
    if (token.empty() || errno == ERANGE || end == token.c_str() || end == nullptr || *end != '\0' ||
        value < 0 || value > std::numeric_limits<unsigned char>::max()) {
        std::ostringstream message;
        message << "Target file line " << lineNumber
                << ": target type must be an integer between 0 and 255 (got '" << token << "').";
        throw std::runtime_error(message.str());
    }
    return static_cast<unsigned char>(value);
}

// Read one complete row. Rows longer than the fixed buffer are rejected rather
// than being mistaken for multiple records.
bool readInputLine(FILE* file, char (&line)[BUF_SIZE], const char* fileType, int lineNumber) {
    if (!std::fgets(line, sizeof(line), file)) return false;
    const size_t length = std::strlen(line);
    if (length > 0 && line[length - 1] != '\n' && !std::feof(file)) {
        int ch;
        while ((ch = std::fgetc(file)) != '\n' && ch != EOF) {} // drain the bad row
        std::ostringstream message;
        message << fileType << " line " << lineNumber << " exceeds " << (BUF_SIZE - 1)
                << " characters; increase BUF_SIZE or shorten the row.";
        throw std::runtime_error(message.str());
    }
    return true;
}

void checkReadError(FILE* file, const char* fileType) {
    if (std::ferror(file))
        throw std::ios_base::failure(std::string("I/O error while reading ") + fileType + ".");
}

void requireExpectedRows(int actual, int expected, const char* fileType) {
    if (actual != expected) {
        std::ostringstream message;
        message << fileType << " contains " << actual << " data rows; expected exactly " << expected << ".";
        throw std::runtime_error(message.str());
    }
}

} // namespace

int count_lines(FILE* file, int counter_start)
{
    if (file == nullptr) return -1;
    if (std::fseek(file, 0, SEEK_SET) != 0) return -1;

    int counter = counter_start;
    bool lineHasContent = false;
    int ch;
    while ((ch = std::fgetc(file)) != EOF) {
        if (ch == '\n') {
            if (lineHasContent) ++counter;
            lineHasContent = false;
        } else if (!std::isspace(static_cast<unsigned char>(ch))) {
            lineHasContent = true;
        }
    }
    if (std::ferror(file)) {
        std::rewind(file);
        return -1;
    }
    if (lineHasContent) ++counter; // include a final line without a newline
    std::rewind(file);
    return counter;
}

__host__ void loadFacetFile(FILE *file, const int totfacets,
                            float* h_fx, float* h_fy, float* h_fz,
                            float* h_fnx, float* h_fny, float* h_fnz,
                            float* h_fux, float* h_fuy, float* h_fuz,
                            float* h_fvx, float* h_fvy, float* h_fvz) {
    if (!file) throw std::invalid_argument("Facet file handle is null.");
    if (totfacets <= 0) throw std::runtime_error("Facet file is empty or has no data rows.");

    float* columns[12] = {h_fx, h_fy, h_fz, h_fnx, h_fny, h_fnz,
                          h_fux, h_fuy, h_fuz, h_fvx, h_fvy, h_fvz};
    for (float* column : columns) if (!column) throw std::invalid_argument("Facet output array is null.");

    char line[BUF_SIZE];
    int row = 0;
    while (readInputLine(file, line, "Facet file", row + 1)) {
        if (isBlankLine(line)) continue;
        if (row >= totfacets) {
            std::ostringstream message;
            message << "Facet file has more than " << totfacets << " data rows (extra row " << row + 1 << ").";
            throw std::runtime_error(message.str());
        }
        const auto fields = splitFields(line, ",:");
        if (fields.size() != 12) {
            std::ostringstream message;
            message << "Facet file line " << row + 1 << " has " << fields.size()
                    << " values; expected exactly 12 (x,y,z:nx,ny,nz:ux,uy,uz:vx,vy,vz).";
            throw std::runtime_error(message.str());
        }
        for (int col = 0; col < 12; ++col)
            columns[col][row] = parseFiniteFloat(fields[col], "Facet file", row + 1, col + 1);
        ++row;
    }
    checkReadError(file, "facet file");
    requireExpectedRows(row, totfacets, "Facet file");
}

__host__ void loadTargetFile(FILE* file, const int nt,
                            float* h_tx, float* h_ty, float* h_tz,
                            float* h_tnx, float* h_tny, float* h_tnz,
                            uChar* h_ttype) {
    if (!file) throw std::invalid_argument("Target file handle is null.");
    if (nt < 0) throw std::runtime_error("Target count cannot be negative.");

    if (nt > 0 && (!h_tx || !h_ty || !h_tz ||
                   !h_tnx || !h_tny || !h_tnz || !h_ttype))
        throw std::invalid_argument("Target output arrays are null.");

    char line[BUF_SIZE];
    int physicalLine = 0;
    int row = 0;

    while (readInputLine(file, line, "Target file", physicalLine + 1)) {
        ++physicalLine;
        if (isBlankLine(line)) continue;

        if (row >= nt) {
            std::ostringstream message;
            message << "Target file has more than " << nt
                    << " target rows (extra row " << physicalLine << ").";
            throw std::runtime_error(message.str());
        }

        const auto fields = splitFields(line, ",");
        if (fields.size() != 3 && fields.size() != 4 && fields.size() != 6 && fields.size() != 7) {
            std::ostringstream message;
            message << "Target file line " << physicalLine << " has " << fields.size()
                    << " values; expected 3, 4, 6, or 7.";
            throw std::runtime_error(message.str());
        }
        h_tx[row] = parseFiniteFloat(fields[0], "Target file", physicalLine, 1);
        h_ty[row] = parseFiniteFloat(fields[1], "Target file", physicalLine, 2);
        h_tz[row] = parseFiniteFloat(fields[2], "Target file", physicalLine, 3);
        h_tnx[row] = 0.0f; h_tny[row] = 0.0f; h_tnz[row] = 1.0f;
        h_ttype[row] = 0;

        if (fields.size() == 4) {
            h_ttype[row] = parseTargetType(fields[3], physicalLine);
        } else if (fields.size() == 6 || fields.size() == 7) {
            h_tnx[row] = parseFiniteFloat(fields[3], "Target file", physicalLine, 4);
            h_tny[row] = parseFiniteFloat(fields[4], "Target file", physicalLine, 5);
            h_tnz[row] = parseFiniteFloat(fields[5], "Target file", physicalLine, 6);
            if (fields.size() == 7) h_ttype[row] = parseTargetType(fields[6], physicalLine);
        }
        ++row;
    }
    checkReadError(file, "target file");
    requireExpectedRows(row, nt, "Target file");
}

__host__ void loadSourceFile(FILE* file, const int ns,
                             float* h_sx, float* h_sy, float* h_sz,
                             float* h_snx, float* h_sny, float* h_snz) {
    if (!file) throw std::invalid_argument("Source file handle is null.");
    if (ns <= 0) throw std::runtime_error("Source file is empty or has no source rows.");
    if (!h_sx || !h_sy || !h_sz || !h_snx || !h_sny || !h_snz)
        throw std::invalid_argument("Source output arrays are null.");

    char line[BUF_SIZE];
    int row = 0;
    while (readInputLine(file, line, "Source file", row + 1)) {
        if (isBlankLine(line)) continue;
        if (row >= ns) throw std::runtime_error("Source file has more rows than allocated source entries.");
        const auto fields = splitFields(line, ",");
        if (fields.size() != 3 && fields.size() != 6) {
            std::ostringstream message;
            message << "Source file line " << row + 1 << " has " << fields.size()
                    << " values; expected exactly 3 or 6.";
            throw std::runtime_error(message.str());
        }
        h_sx[row] = parseFiniteFloat(fields[0], "Source file", row + 1, 1);
        h_sy[row] = parseFiniteFloat(fields[1], "Source file", row + 1, 2);
        h_sz[row] = parseFiniteFloat(fields[2], "Source file", row + 1, 3);
        h_snx[row] = 0.0f; h_sny[row] = 0.0f; h_snz[row] = 1.0f;
        if (fields.size() == 6) {
            h_snx[row] = parseFiniteFloat(fields[3], "Source file", row + 1, 4);
            h_sny[row] = parseFiniteFloat(fields[4], "Source file", row + 1, 5);
            h_snz[row] = parseFiniteFloat(fields[5], "Source file", row + 1, 6);
        }
        ++row;
    }
    checkReadError(file, "source file");
    requireExpectedRows(row, ns, "Source file");
}

__host__ void loadAttenPrismFile(FILE* file, const int nPrisms,
                                 float* h_alphas,
                                 float* h_attXmin, float* h_attXmax,
                                 float* h_attYmin, float* h_attYmax,
                                 float* h_attZmin, float* h_attZmax,
                                 SimulationParameters par) {
    if (!file) throw std::invalid_argument("Attenuation geometry file handle is null.");
    if (nPrisms <= 0) throw std::runtime_error("Attenuation geometry file is empty.");
    if (!h_alphas || !h_attXmin || !h_attXmax || !h_attYmin || !h_attYmax || !h_attZmin || !h_attZmax)
        throw std::invalid_argument("Attenuation geometry output arrays are null.");

    char line[BUF_SIZE];
    int row = 0;
    while (readInputLine(file, line, "Attenuation geometry file", row + 1)) {
        if (isBlankLine(line)) continue;
        if (row >= nPrisms) throw std::runtime_error("Attenuation geometry file has more rows than allocated prisms.");
        const auto fields = splitFields(line, ",");
        if (fields.size() != 7) {
            std::ostringstream message;
            message << "Attenuation geometry line " << row + 1 << " has " << fields.size()
                    << " values; expected exactly 7 (conductivity and six bounds).";
            throw std::runtime_error(message.str());
        }
        const float conductivity = parseFiniteFloat(fields[0], "Attenuation geometry file", row + 1, 1);
        if (conductivity < 0.0f)
            throw std::runtime_error("Attenuation geometry line " + std::to_string(row + 1) + ": conductivity must be non-negative.");
        h_attXmin[row] = parseFiniteFloat(fields[1], "Attenuation geometry file", row + 1, 2);
        h_attYmin[row] = parseFiniteFloat(fields[2], "Attenuation geometry file", row + 1, 3);
        h_attZmin[row] = parseFiniteFloat(fields[3], "Attenuation geometry file", row + 1, 4);
        h_attXmax[row] = parseFiniteFloat(fields[4], "Attenuation geometry file", row + 1, 5);
        h_attYmax[row] = parseFiniteFloat(fields[5], "Attenuation geometry file", row + 1, 6);
        h_attZmax[row] = parseFiniteFloat(fields[6], "Attenuation geometry file", row + 1, 7);
        if (h_attXmin[row] > h_attXmax[row] || h_attYmin[row] > h_attYmax[row] || h_attZmin[row] > h_attZmax[row])
            throw std::runtime_error("Attenuation geometry line " + std::to_string(row + 1) + ": each minimum bound must be <= its maximum bound.");

        const float eps_pp = conductivity / (2.0f * 3.14159265358979323846f * par.f0 * par.eps_0);
        float alpha = std::sqrt(1.0f + (eps_pp / par.eps_2) * (eps_pp / par.eps_2)) - 1.0f;
        alpha = std::sqrt(0.5f * par.eps_2 * alpha);
        alpha = (alpha * 2.0f * 3.14159265358979323846f) / par.lam;
        if (!std::isfinite(alpha))
            throw std::runtime_error("Attenuation geometry line " + std::to_string(row + 1) + ": calculated attenuation is not finite.");
        h_alphas[row] = alpha;
        ++row;
    }
    checkReadError(file, "attenuation geometry file");
    requireExpectedRows(row, nPrisms, "Attenuation geometry file");
}

__host__ void loadRxWindowPositions(FILE* file,
                                    const int ns,
                                    float* h_rx_window_positions) {
    if (!file) throw std::invalid_argument("Rx window position file handle is null.");
    if (ns <= 0 || !h_rx_window_positions)
        throw std::invalid_argument("Rx window positions require a positive source count and output array.");

    char line[BUF_SIZE];
    int row = 0;
    while (readInputLine(file, line, "Rx window position file", row + 1)) {
        if (isBlankLine(line)) continue;
        if (row >= ns) throw std::runtime_error("Rx window position file has more rows than sources.");
        const auto fields = splitFields(line, ",");
        if (fields.size() != 1) {
            std::ostringstream message;
            message << "Rx window position file line " << row + 1 << " has " << fields.size()
                    << " values; expected exactly 1.";
            throw std::runtime_error(message.str());
        }
        h_rx_window_positions[row] = parseFiniteFloat(fields[0], "Rx window position file", row + 1, 1);
        ++row;
    }
    checkReadError(file, "Rx window position file");
    requireExpectedRows(row, ns, "Rx window position file");
}

__host__ void remove_s_txt_files(const std::string& dir)
{
    DIR* dp = opendir(dir.c_str());
    if (!dp) {
        std::cerr << "Invalid directory\n";
        return;
    }

    struct dirent* entry;
    while ((entry = readdir(dp)) != nullptr) {

        // Skip "." and ".."
        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0)
            continue;

        std::string filename(entry->d_name);

        // Must start with 's'
        if (filename.empty() || filename[0] != 's')
            continue;

        // Must end with ".txt"
        if (filename.size() < 5 ||
            filename.substr(filename.size() - 4) != ".txt")
            continue;

        // Build full path
        std::string fullpath = dir + "/" + filename;

        // Remove file
        if (unlink(fullpath.c_str()) == 0) {
            std::cout << "Clearing write directory... Removed: "
                      << fullpath << "         \r";
        }
    }

    closedir(dp);
    std::cout << "\n" << std::endl;
}



__host__ void loadGainFile(FILE* file, const int ns,
                           float* h_gRefl, float* h_gRefr) {
    if (!file) throw std::invalid_argument("Gain file handle is null.");
    if (ns <= 0 || !h_gRefl || !h_gRefr)
        throw std::invalid_argument("Gain file requires a positive source count and output arrays.");

    char line[BUF_SIZE];
    int row = 0;
    while (readInputLine(file, line, "Gain file", row + 1)) {
        if (isBlankLine(line)) continue;
        if (row >= ns) throw std::runtime_error("Gain file has more rows than sources.");
        const auto fields = splitFields(line, ",");
        if (fields.size() != 2) {
            std::ostringstream message;
            message << "Gain file line " << row + 1 << " has " << fields.size()
                    << " values; expected exactly 2 (surface gain, subsurface gain).";
            throw std::runtime_error(message.str());
        }
        h_gRefl[row] = parseFiniteFloat(fields[0], "Gain file", row + 1, 1);
        h_gRefr[row] = parseFiniteFloat(fields[1], "Gain file", row + 1, 2);
        ++row;
    }
    checkReadError(file, "gain file");
    requireExpectedRows(row, ns, "Gain file");
    std::cout << "Gain file loaded successfully with " << row << " entries." << std::endl;
}


void debugSaveSignal(const char* outdir,
                     const char* name,
                     int is, int it,
                     cuFloatComplex* data,
                     int nr,
                     int include_t){

    char filename[256];

    if (include_t)
        snprintf(filename, sizeof(filename), "%s/%s_s%06d_t%02d.txt", outdir, name, is, it);
    else
        snprintf(filename, sizeof(filename), "%s/%s_s%06d.txt", outdir, name, is);

    saveSignalToFile(filename, data, nr);

}

