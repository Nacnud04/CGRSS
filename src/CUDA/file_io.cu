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
#include <iomanip>
#include <initializer_list>
#include <string>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <system_error>
#include <vector>
#include <stdexcept>
#include <utility>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>

using json = nlohmann::json;


#define PI 3.14159265358979323846f


// check float against constraints
void checkFloatConstraints(
    const float value, const char* key, FloatConstraint constraint) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(std::string(key) + " must be finite.");
    }
    if (constraint == FloatConstraint::Positive && value <= 0.0f) {
        throw std::runtime_error(std::string(key) + " must be positive.");
    }
    if (constraint == FloatConstraint::NonNegative && value < 0.0f) {
        throw std::runtime_error(std::string(key) + " must be non-negative.");
    }
    if (constraint == FloatConstraint::NonZero && value == 0.0) {
        throw std::runtime_error(std::string(key) + " must be non-zero.");
    }
    if (constraint == FloatConstraint::GeqOne && value < 1.0) {
        throw std::runtime_error(std::string(key) + " must be greater than or equal to one.");
    }
}


// tool to load and validate parameters from json
float getRequiredFloat(
    const json& j, const char* key, FloatConstraint constraint) {
    
    // get float
    const float value = j.at(key).get<float>();

    // check constraints
    checkFloatConstraints(value, key, constraint);

    return value;

}

// equivalent but for optional parameters
float getOptionalFloat(
    const json& j, const char* key, FloatConstraint constraint, const float default_val) {
    
    // get float or default value if unpopulated
    const float value = j.value(key, default_val);

    // check constraints
    checkFloatConstraints(value, key, constraint);

    return value;

}


// parse just the source parameters
__host__ void ParseSourceParameters(const json& j, SimulationParameters& params) {

    // start with simulation geometry
    params.source_path_file = j.value("source_path_file", std::string("NONE"));
    if (params.source_path_file == "NONE") {
        std::cout << "No source geometry file found, using linear source spacing along x." << std::endl;
        params.sy  = getRequiredFloat(j,  "sy", FloatConstraint::Finite);
        params.sz  = getRequiredFloat(j,  "sz", FloatConstraint::Finite);
        params.sx0 = getRequiredFloat(j, "sx0", FloatConstraint::Finite);
        params.sdx = getRequiredFloat(j, "sdx", FloatConstraint::Finite);
        params.ns  = getRequiredFloat(j,  "ns", FloatConstraint::Positive);
    }
    
    // source normal multiplier
    params.source_normal_multiplier = getOptionalFloat(
        j, "source_normal_multiplier", FloatConstraint::Finite, 1.0f
    );

    // source altitude
    // this is used when estimating facet count for non z-oriented normals
    params.altitude = getOptionalFloat(
        j, "altitude", FloatConstraint::NonNegative, 0.0f
    );
    
    // radar system parameters
    params.f0       = getRequiredFloat(j, "frequency", FloatConstraint::Positive   );
    params.B        = getRequiredFloat(j, "bandwidth", FloatConstraint::Positive   );
    params.P        = getRequiredFloat(j,     "power", FloatConstraint::NonNegative);
    params.aperture = getRequiredFloat(j,  "aperture", FloatConstraint::Positive   );

    // system gains
    params.gainFile = j.value("gain_pattern_file", std::string("NONE"));
    if (params.gainFile == "NONE") {
        params.Grefr = getRequiredFloat(j, "subsurface_gain", FloatConstraint::Finite);
        params.Grefl = getRequiredFloat(j,    "surface_gain", FloatConstraint::Finite);
    } else {
        std::cout << "Gain pattern file found: " << params.gainFile << std::endl;
        // Per-source gains are loaded later; initialize these scalar fallbacks.
        params.Grefr = 0.0f;
        params.Grefl = 0.0f;
    }

    // window on transimt chirp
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

}


// parse scattering parameters
__host__ void ParseScatterParameters(const json& j, SimulationParameters& params) {

    // sub-facet RMS height
    params.rms_h = getOptionalFloat(j, "rms_height", FloatConstraint::NonNegative, 0.0f);

    // illuminated facet estimation buffer
    params.buff  = getOptionalFloat(j, "buff", FloatConstraint::GeqOne, 1.1f);

    // facet size
    params.fs = getRequiredFloat(j, "fs", FloatConstraint::Positive);

    // target facet size
    params.target_size = getOptionalFloat(j, "target_size", FloatConstraint::Positive, params.fs);
    params.rerad_funct = j["rerad_funct"];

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

}


// parse material parameters
__host__ void ParseMaterialParameters(const json& j, SimulationParameters& params) {

    // bulk material properties
    params.eps_1 = getRequiredFloat(j, "eps_1", FloatConstraint::Positive);
    params.eps_2 = getRequiredFloat(j, "eps_2", FloatConstraint::Positive);
    params.sig_1 = getRequiredFloat(j, "sig_1", FloatConstraint::NonNegative);
    params.sig_2 = getRequiredFloat(j, "sig_2", FloatConstraint::NonNegative);

    // attenuation geometry file
    params.atten_geom_path = j.value("attenuation_geometry_file", std::string("NONE"));

}


// parse window parameters
__host__ void ParseWindowParameters(const json& j, SimulationParameters& params) {

    // parse window parameters
    params.smpl = getRequiredFloat(j, "rx_sample_rate", FloatConstraint::Positive);
    const float rxWindowM = getRequiredFloat(j, "rx_window_m", FloatConstraint::Positive);

    // check for an rx opening window file
    params.rxWindowPositionFile = j.value("rx_window_position_file", std::string("NONE"));

    // rx window start and end
    if (params.rxWindowPositionFile == "NONE") {
        params.rst = getRequiredFloat(j, "rx_window_offset_m", FloatConstraint::NonNegative);
        const float rxWindowEnd = params.rst + rxWindowM;
        std::cout << "Sampling window: " << params.rst << " to " << rxWindowEnd << " m, ";
    } else {
        params.rst = 0.0f; // overriden by positions in file later
    }

    // compute receive window sample count
    const double nrExact = (static_cast<double>(rxWindowM) / params.c) * params.smpl;
    params.nr  = static_cast<decltype(params.nr)>(nrExact);
    // make sure the receive window has at lease one sample
    if (params.nr < 1) {
        throw std::runtime_error("Invalid parameters 'rx_window_m' and 'rx_sample_rate': calculated sample count is zero.");
    }

    // compute sample spacing
    params.dr  = rxWindowM / static_cast<float>(params.nr);
    params.dt  = params.dr / 299792458.0f;
    // check if valid
    if (!std::isfinite(params.dr) || !std::isfinite(params.dt) || !std::isfinite(params.ks)) {
        throw std::runtime_error("Invalid simulation parameters: derived range/time spacing or roughness parameter is not finite.");
    }

}

// processing parameters
__host__ void ParseProcessingParameters(const json& j, SimulationParameters& params) {

    // processing parameters
    params.convolution = j["convolution"];
    params.convolution_linear = j["convolution_linear"];
    params.lossless = j["lossless"];
    params.incoherent = j.value("incoherent", false);
    params.disable_surface = j.value("disable_surface", false);
    params.fresnel = j.value("fresnel", false); // restrict processing domain to fresnel zone?

    // enable split of output into a coherent and incoherent power
    // output will instead be [P_coh P_inc] as opposed to [Re Im]
    params.coh_inc_output = j.value("coherent_incoherent_output", false); 

    // debug parameters
    params.debug_surface = j.value("debug_surface", false);

}

// calculate attenuation
float calculateAttenuation(
    float conductivity, float permittivity, float frequency,
    float vacuumPermittivity, float wavelength
) {
    const float eps_pp = conductivity / (2.0f * PI * frequency * vacuumPermittivity);
    const float ratio  = eps_pp / permittivity;
    const float alpha  = std::sqrt(
        0.5f * permittivity * (std::sqrt(1.0f + ratio * ratio) - 1.0f)
    );
    return alpha * 2.0f * PI / wavelength;
}

// computed simulation parameters
__host__ void ComputeParameters(const json& j, SimulationParameters& params) {

    // compute the range resolution from bandwidth
    params.rng_res = params.c / params.B;
    params.lam = params.c / params.f0;
    params.k = 2 * params.pi / params.lam;

    // compute linear gains from dB values
    params.Grefr_lin = pow(10, params.Grefr / 10.f);
    params.Grefl_lin = pow(10, params.Grefl / 10.f);

    // make sure computed parameters are finite
    if (!std::isfinite(params.lam) || !std::isfinite(params.k) ||
        !std::isfinite(params.rng_res) || !std::isfinite(params.Grefr_lin) ||
        !std::isfinite(params.Grefl_lin)) {
        throw std::runtime_error("Invalid simulation parameters: derived frequency, wavelength, range resolution, or gain is not finite.");
    }

    // EM roughness
    params.ks = params.k * params.rms_h;

    // wavespeeds and attenuation coefficients
    params.c_1 = params.c / sqrt(params.eps_1);
    params.c_2 = params.c / sqrt(params.eps_2);
    params.nu_1 = params.nu0 / sqrt(params.eps_1);
    params.nu_2 = params.nu0 / sqrt(params.eps_2);

    // attenuation coefficient for medium 1 and 2 (nepers per meter)
    params.alpha1  = calculateAttenuation(
        params.sig_1, params.eps_1, params.f0, params.eps_0, params.lam
    );
    params.alpha2  = calculateAttenuation(
        params.sig_2, params.eps_2, params.f0, params.eps_0, params.lam
    );

    // make sure wavespeeds and attenuation coefficients are finite
    if (!std::isfinite(params.c_1) || !std::isfinite(params.c_2) ||
        !std::isfinite(params.nu_1) || !std::isfinite(params.nu_2) ||
        !std::isfinite(params.alpha1) || !std::isfinite(params.alpha2))
        throw std::runtime_error("Invalid material parameters: derived wave speeds or attenuation are not finite.");

}


// parse simulation parameter from JSON file and return param struct
__host__ SimulationParameters parseSimulationParameters(const std::string& filename) {
    std::ifstream file(filename);
    
    // check if file was able to be opened
    if (!file.is_open()) {
        throw std::ios_base::failure("Could not open JSON file: " + filename);
    }

    // make sure json can be parsed successfully
    json j;
    try {file >> j;} catch (const json::exception& e) {
        throw std::runtime_error("Invalid JSON in '" + filename + "': " + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error("Invalid parameter file '" + filename + "': the JSON root must be an object.");
    }

    SimulationParameters params;

    ParseSourceParameters(j, params);
    ParseScatterParameters(j, params);
    ParseMaterialParameters(j, params);
    ParseWindowParameters(j, params);
    ParseProcessingParameters(j, params);

    ComputeParameters(j, params);
    
    return params;
}


// ------------------------------------------------------------------------------------------------
// REPORT SIMULATION PARAMETERS 

namespace {

const char* roughnessModelName(RoughnessModel model) {
    switch (model) {
        case SPECULAR:           return "Specular";
        case COHERENT_SPECULAR:  return "Coherent specular";
        case SIMPLE_BACKSCATTER: return "Simple backscatter";
        default:                 return "Unknown";
    }
}

const char* windowName(WindowTypes window) {
    switch (window) {
        case NO_WINDOW:               return "None";
        case BLACKMAN_WINDOW:         return "Blackman";
        case BLACKMAN_EXACT_WINDOW:   return "Blackman exact";
        case NUTTALL_WINDOW:          return "Nuttall";
        case BLACKMAN_NUTTALL_WINDOW: return "Blackman-Nuttall";
        default:                      return "Unknown";
    }
}

} // namespace


__host__ void printSimulationParameters(
    const std::string& paramFile, const std::string& outputDir, const SimulationParameters& p)
{
    constexpr int KEY_W = 19;
    constexpr int VAL_W = 21;

    // Numeric formatting
    auto num = [](double value, const char* unit = "") {
        std::ostringstream ss;
        ss << std::setprecision(5) << std::defaultfloat << value;
        if (unit[0] != '\0') ss << " " << unit;
        return ss.str();
    };

    // Two parameter/value pairs per row
    auto row = [&](const std::string& k1, const std::string& v1,
                   const std::string& k2, const std::string& v2)
    {
        std::cout << "  | "
                  << std::left << std::setw(KEY_W) << k1 << " | "
                  << std::right << std::setw(VAL_W) << v1 << " | "
                  << std::left << std::setw(KEY_W) << k2 << " | "
                  << std::right << std::setw(VAL_W) << v2 << " |\n";
    };

    auto row1 = [&](const std::string& k, const std::string& v) {
        row(k, v, "", "");
    };

    // append a right-hand border at the table's fixed width
    auto printBorderedLine = [&](const std::string& text) {
        const size_t width = 2 * KEY_W + 2 * VAL_W + 14;

        std::cout << text
                << std::string(text.size() < width
                                    ? width - text.size() : 0, ' ')
                << "|\n";
    };

    auto section = [&](const char* name) {
        printBorderedLine(std::string(" "));
        printBorderedLine("[" + std::string(name) + "]");
    };

    // Boolean display
    auto onOff = [](bool value) {
        return value ? std::string("Enabled")
                     : std::string("Disabled");
    };

    std::cout << "\n"
              << "==============================================================================================="
              << "\n                                   SIMULATION CONFIGURATION\n"
              << "===============================================================================================\n";

    printBorderedLine("Parameter file      : " + paramFile);
    printBorderedLine("Exporting traces to : " + outputDir);

    section("Input Files");
    if (p.source_path_file != "NONE") {
        printBorderedLine("Source location:      " + p.source_path_file);
    } 
    if (p.gainFile != "NONE") {
        printBorderedLine("Gain pattern:         " + p.gainFile);
    }
    if (p.rxWindowPositionFile != "NONE") {
        printBorderedLine("Rx opening window:    " + p.rxWindowPositionFile);
    }
    if (p.atten_geom_path != "NONE") {
        printBorderedLine("Attenuation geometry: " + p.atten_geom_path);
    }

    section("Geometry / Inputs");

    if (p.source_path_file == "NONE") {
        row("Source layout", "Linear X",
            "Sources", std::to_string(p.ns));

        row("Source X0", num(p.sx0, "m"),
            "Source dX", num(p.sdx, "m"));

        row("Source Y", num(p.sy, "m"),
            "Source Z", num(p.sz, "m"));
    } 

    if (p.altitude > 0.0f)
        row1("Source altitude", num(p.altitude, "m"));

    if (p.source_normal_multiplier != 1.0f)
        row1("Normal multiplier", num(p.source_normal_multiplier));

    section("Radar");

    row("Frequency", num(p.f0 / 1.0e6f, "MHz"),
        "Bandwidth", num(p.B / 1.0e6f, "MHz"));

    row("Wavelength", num(p.lam, "m"),
        "Range resolution", num(p.rng_res, "m"));

    row("Transmit power", num(p.P, "W"),
        "Aperture", num(p.aperture, "deg"));

    if (p.gainFile == "NONE") {
        row("Surface gain", num(p.Grefl, "dB"),
            "Subsurface gain", num(p.Grefr, "dB"));
    }


    section("Materials");

    row("Permittivity 1", num(p.eps_1),
        "Permittivity 2", num(p.eps_2));

    row("Conductivity 1", num(p.sig_1, "S/m"),
        "Conductivity 2", num(p.sig_2, "S/m"));

    row("Wave speed 1", num(p.c_1, "m/s"),
        "Wave speed 2", num(p.c_2, "m/s"));


    section("Receiver");

    row("Sample rate", num(p.smpl / 1.0e6f, "MHz"),
        "Samples", std::to_string(p.nr));

    row("Window length", num(p.nr * p.dr, "m"),
        "Sample spacing", num(p.dr, "m"));

    if (p.rxWindowPositionFile == "NONE")
        row1("Window offset", num(p.rst, "m"));


    section("Surface");

    row("Facet size", num(p.fs, "m"),
        "Buffer factor", num(p.buff));


    if (!p.lossless) {

        section("Scattering");

        row("Roughness model",
            roughnessModelName(p.roughness_model),
            "RMS height", num(p.rms_h, "m"));

        row("Roughness (ks)", num(p.ks),
            "Target size", num(p.target_size, "m"));

        row1("Reradiation function",
             std::to_string(p.rerad_funct));
    }


    if (p.window != NO_WINDOW) {
        section("Windowing");
        row1("Chirp window", windowName(p.window));
    }

    // These are reporting baselines, not defaults assigned by
    // parseSimulationParameters(). Adjust them to match your
    // normal/default simulation configuration.
    constexpr bool DEFAULT_CONVOLUTION        = true;
    constexpr bool DEFAULT_CONVOLUTION_LINEAR = false;
    constexpr bool DEFAULT_LOSSLESS           = true;

    std::vector<std::pair<std::string, std::string>> changes;

    auto checkOption = [&](const char* name,
                           bool value,
                           bool defaultValue)
    {
        if (value != defaultValue)
            changes.emplace_back(name, onOff(value));
    };

    checkOption("Convolution", p.convolution,
                DEFAULT_CONVOLUTION);

    checkOption("Linear convolution", p.convolution_linear,
                DEFAULT_CONVOLUTION_LINEAR);

    checkOption("Lossless", p.lossless,
                DEFAULT_LOSSLESS);

    checkOption("Incoherent", p.incoherent, false);
    checkOption("Disable surface", p.disable_surface, false);
    checkOption("Fresnel restriction", p.fresnel, false);

    checkOption("Coherent/incoherent output",
                p.coh_inc_output, false);

    checkOption("Surface debugging", p.debug_surface, false);

    if (!changes.empty()) {

        section("Non-default Processing Options");

        for (size_t i = 0; i < changes.size(); i += 2) {

            const auto& a = changes[i];

            if (i + 1 < changes.size()) {
                const auto& b = changes[i + 1];
                row(a.first, a.second, b.first, b.second);
            }
            else {
                row1(a.first, a.second);
            }
        }
    }

    std::cout
        << "===============================================================================================\n"
        << std::endl;
}



// ------------------------------------------------------------------------------------------------
// FILESYSTEM CHECKS


// make sure a file exists. if not throw an exception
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


// make sure a directory exists. if not throw an exception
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


// ------------------------------------------------------------------------------------------------
// UTILITES FOR LOADING FILES

#define BUF_SIZE 4096

namespace {

    // trim a line
    std::string trimCopy(const std::string& input) {
        
        // get starting position
        const size_t first = input.find_first_not_of(" \t\r\n\f\v");
        if (first == std::string::npos) return std::string();
    
        // get the end position
        const size_t last = input.find_last_not_of(" \t\r\n\f\v");
        
        // return valid region
        return input.substr(first, last - first + 1);
    
    }

    // check if a line is empty
    bool isBlankLine(const char* line) {
        if (line == nullptr) return true; // if line is null, line must be empty
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(line); *p; ++p) {
            if (!std::isspace(*p)) return false; // if there is anything but spaces, line isnt empty
        }
        return true;
    }

    // split a line into multiple fields
    std::vector<std::string> splitFields(const std::string& line, const char* delimiters) {
        
        // array for fields and fields counter
        std::vector<std::string> fields;
        size_t begin = 0;
        
        // fill array and count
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

    // require a certain number of fields in a row
    void requireFieldCount(
        const std::vector<std::string>& fields,
        size_t expected,
        const char* fileType,
        int lineNumber) {
        
        // if number of fields is what is expected continue
        if (fields.size() == expected)
            return;

        // otherwise report an error message
        std::ostringstream message;

        message << fileType << " line " << lineNumber << " has "
                << fields.size() << " values; expected exactly " 
                << expected << ".";

        throw std::runtime_error(message.str());
        
    }

    // require one of several permitted field counts
    void requireAllowedFieldCounts(
        const std::vector<std::string>& fields,
        std::initializer_list<size_t> allowed,
        const char* fileType,
        int lineNumber) {

        // number of fields is in allowed list, continue as normal
        for (size_t count : allowed) {
            if (fields.size() == count) return;
        }

        // if the number of fields isn't in the allowed list error
        std::ostringstream message;

        message << fileType << " line " << lineNumber << " has "
                << fields.size() << " values; expected ";

        // count the number of fields to report for error
        bool first = true;
        for (size_t count : allowed) { 
            if (!first) message << ", ";
            message << count;
            first = false;
        }
        message << ".";

        // throw error
        throw std::runtime_error(message.str());

    }

    // parse a single float
    float parseFiniteFloat(const std::string& token, const char* fileType, int lineNumber, int column) {
        
        // if float is empty, error
        if (token.empty()) {
            std::ostringstream message;
            message << fileType << " line " << lineNumber << ": empty value in column " << column;
            throw std::runtime_error(message.str());
        }
        errno = 0;

        // make sure float is finite, and valid, if not error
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

    // parse target type integer
    unsigned char parseTargetType(const std::string& token, int lineNumber) {
        
        // target type must be valid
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

    // read input row.
    // rows longer than the fixed buffer are rejected
    bool readInputLine(FILE* file, char (&line)[BUF_SIZE], const char* fileType, int lineNumber) {
        
        // read line. return false if reading failed.
        if (!std::fgets(line, sizeof(line), file)) return false;
        
        // line length
        const size_t length = std::strlen(line);
        
        // read line should fit within buffer. if not something is either wrong,
        // or the buffer is too small.
        if (length > 0 && line[length - 1] != '\n' && !std::feof(file)) {
            int ch;
            while ((ch = std::fgetc(file)) != '\n' && ch != EOF) {} // drain the bad row
            std::ostringstream message;
            message << fileType << " line " << lineNumber << " exceeds " << (BUF_SIZE - 1)
                    << " characters; increase BUF_SIZE or shorten the row.";
            throw std::runtime_error(message.str());
        }

        // return true if there were no issues
        return true;
    
    }

    // check for a read error
    void checkReadError(FILE* file, const char* fileType) {
        
        if (std::ferror(file))
            throw std::ios_base::failure(std::string("I/O error while reading ") + fileType + ".");
    
    }

    // require a file to hit a linecount
    void requireExpectedRows(int actual, int expected, const char* fileType) {

        // throw an error if actual linecount isnt the expected linecount
        if (actual != expected) {
            std::ostringstream message;
            message << fileType << " contains " << actual << " data rows; expected exactly " << expected << ".";
            throw std::runtime_error(message.str());
        }

    }

    // generic text-file reader
    // this handles file validation, reading complete lintes, skipping blank lines, tracking
    // physical line numbers, checking row allocation limits, splitting fields, calling a file
    // specific row parser, checking read errors, and verifying expected row count
    
    // the use of a template allows each loader to specify custom parsing logic without
    // requiring separate file reading implementations
    template<typename RowParser>
    void readDataRows(
        FILE* file,
        int expectedRows,
        const char* fileType,
        const char* delimiters,
        RowParser parseRow) {
     
        // ensure file handle isn't null
        if (file == nullptr) {
            throw std::invalid_argument(
                std::string(fileType) + ": file handle is null."
            );
        }

        // validate expected row count
        if (expectedRows < 0) {
            throw std::invalid_argument(
                std::string(fileType) + ": expected row count cannot be negative."
            );
        }

        // setup line buffer and counters
        char line[BUF_SIZE];
        int row = 0;
        int physicalLine = 0;

        // read
        while (readInputLine(file, line, fileType, physicalLine + 1)) {

            ++physicalLine;

            // ignore blank lines
            if (isBlankLine(line)) continue;

            // prevent writing beyond expected arrays
            if (row >= expectedRows) {
                std::ostringstream message;
                message << fileType << " contains more than " << expectedRows
                        << " data rows (extra row at line " << physicalLine
                        << ").";
            }

            // split row into fields
            const auto fields = splitFields(line, delimiters);

            // delegate file-specific parsing
            parseRow(fields, row, physicalLine);

            ++row;

        }

        // check for IO errors
        checkReadError(file, fileType);

        // verify final number of data rows
        requireExpectedRows(row, expectedRows, fileType);

    }

    // helper to parse floats over columns
    void parseFloatColumns(
        const std::vector<std::string>& fields,
        int startColumn, int count, float* const* outputs, int row,
        const char* fileType, int lineNumber
    ) {
        for (int i = 0; i < count; ++i) {
            outputs[i][row] = parseFiniteFloat(
                fields[startColumn + i], fileType, lineNumber, startColumn + i + 1
            );
        }
    }

} // namespace


// line counter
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


// ------------------------------------------------------------------------------------------------
// INPUT FILE LOADING

__host__ void loadFacetFile(FILE *file, const int totfacets,
                            float* h_fx, float* h_fy, float* h_fz,
                            float* h_fnx, float* h_fny, float* h_fnz,
                            float* h_fux, float* h_fuy, float* h_fuz,
                            float* h_fvx, float* h_fvy, float* h_fvz) {

    // check facet count
    if (totfacets <= 0) throw std::runtime_error("Facet file is empty or has no data rows.");

    // define columns in data file
    float* columns[12] = {h_fx, h_fy, h_fz, h_fnx, h_fny, h_fnz,
                          h_fux, h_fuy, h_fuz, h_fvx, h_fvy, h_fvz};
    
    // make sure all arrays are valid
    for (float* column : columns) {
        if (!column) throw std::invalid_argument("Facet output array is null.");
    }

    // use template to read file
    readDataRows(
        file, totfacets, "Facet file", ",:",
        [&](const auto& fields, int row, int line)
        {
            // how to split/define fields
            requireFieldCount(fields, 12, "Facet file", line);
            // how to parse each field
            parseFloatColumns(
                fields, 0, 12, columns, row, "Facet file", line
            );
        }
    );
}

__host__ void loadTargetFile(FILE* file, const int nt,
                            float* h_tx, float* h_ty, float* h_tz,
                            float* h_tnx, float* h_tny, float* h_tnz,
                            uChar* h_ttype) {
    
    // check valid target count
    if (nt < 0) throw std::runtime_error("Target count cannot be negative.");

    // make sure output arrays are valid
    if (nt > 0 && (!h_tx || !h_ty || !h_tz ||
                   !h_tnx || !h_tny || !h_tnz || !h_ttype)) {
        throw std::invalid_argument("Target output arrays are null.");
    }

    // read in file
    readDataRows(
        file, nt, "Target file", ",",
        [&](const auto& fields, int row, int line) {
            
            // check valid field counts
            requireAllowedFieldCounts(
                fields, {3, 4, 6, 7}, "Target file", line
            );

            // parse position data
            h_tx[row] = parseFiniteFloat(fields[0], "Target file", line, 1);
            h_ty[row] = parseFiniteFloat(fields[1], "Target file", line, 2);
            h_tz[row] = parseFiniteFloat(fields[2], "Target file", line, 3);

            // default normal
            h_tnx[row] = 0.0f;
            h_tny[row] = 0.0f;
            h_tnz[row] = 1.0f;

            // default target type
            h_ttype[row] = 0;

            // position + target type
            if (fields.size() == 4) {
                h_ttype[row] = parseTargetType(fields[3], line);
            }

            // position + normal
            else if (fields.size() == 6 || fields.size() == 7) {
                // normals
                h_tnx[row] = parseFiniteFloat(fields[3], "Target file", line, 4);
                h_tny[row] = parseFiniteFloat(fields[4], "Target file", line, 5);
                h_tnz[row] = parseFiniteFloat(fields[5], "Target file", line, 6);
                // optional target type
                if (fields.size() == 7) {
                    h_ttype[row] = parseTargetType(fields[6], line);
                }
            }
        }
    );
}

__host__ void loadSourceFile(FILE* file, const int ns,
                             float* h_sx, float* h_sy, float* h_sz,
                             float* h_snx, float* h_sny, float* h_snz) {
    
    // make sure source vount is valid
    if (ns <= 0) throw std::runtime_error("Source file is empty or has no source rows.");
    
    // make sure source arrays are valid
    if (!h_sx || !h_sy || !h_sz || !h_snx || !h_sny || !h_snz) {
        throw std::invalid_argument("Source output arrays are null.");
    }

    // read file
    readDataRows(
        file, ns, "Source file", ",",
        [&](const auto& fields, int row, int line) {
            
            // valid field counts
            requireAllowedFieldCounts(fields, {3, 6}, "Source file", line);

            // source position parsing
            h_sx[row] = parseFiniteFloat(fields[0], "Source file", line, 1);
            h_sy[row] = parseFiniteFloat(fields[1], "Source file", line, 2);
            h_sz[row] = parseFiniteFloat(fields[2], "Source file", line, 3);

            // default source normal
            h_snx[row] = 0.0f;
            h_sny[row] = 0.0f;
            h_snz[row] = 1.0f;

            // optional source normal
            if (fields.size() == 6) {
                h_snx[row] = parseFiniteFloat(fields[3], "Source file", line, 4);
                h_sny[row] = parseFiniteFloat(fields[4], "Source file", line, 5);
                h_snz[row] = parseFiniteFloat(fields[5], "Source file", line, 6);
            }
        
        }
    );

}

__host__ void loadAttenPrismFile(FILE* file, const int nPrisms,
                                 float* h_alphas,
                                 float* h_attXmin, float* h_attXmax,
                                 float* h_attYmin, float* h_attYmax,
                                 float* h_attZmin, float* h_attZmax,
                                 const SimulationParameters& par) {

    //  make sure attenuation prism count is valid
    if (nPrisms <= 0) throw std::runtime_error("Attenuation geometry file is empty.");
    
    // validate output arrays
    if (!h_alphas || !h_attXmin || !h_attXmax || !h_attYmin || !h_attYmax || !h_attZmin || !h_attZmax) {
        throw std::invalid_argument("Attenuation geometry output arrays are null.");
    }

    // read file
    readDataRows(
        file, nPrisms, "Attenuation geometry file", ",",
        [&](const auto& fields, int row, int line){

            // check field count
            requireFieldCount(fields, 7, "Attenuation geometry file", line);

            // parse conductivity
            const float conductivity = parseFiniteFloat(
                fields[0], "Attenuation geometry file", line, 1
            );

            // make sure conductivity is positive
            if (conductivity < 0.0f) {
                throw std::runtime_error("Attenuation geometry line " + std::to_string(line) + ": conductivity must be non-negative.");
            }

            // prism bounds
            h_attXmin[row] = parseFiniteFloat(fields[1], "Attenuation geometry file", line, 2);
            h_attYmin[row] = parseFiniteFloat(fields[2], "Attenuation geometry file", line, 3);
            h_attZmin[row] = parseFiniteFloat(fields[3], "Attenuation geometry file", line, 4);
            h_attXmax[row] = parseFiniteFloat(fields[4], "Attenuation geometry file", line, 5);
            h_attYmax[row] = parseFiniteFloat(fields[5], "Attenuation geometry file", line, 6);
            h_attZmax[row] = parseFiniteFloat(fields[6], "Attenuation geometry file", line, 7);

            // make sure prism bounds make sense
            if (h_attXmin[row] > h_attXmax[row] ||
                h_attYmin[row] > h_attYmax[row] ||
                h_attZmin[row] > h_attZmax[row]) {
                throw std::runtime_error("Attenuation geometry line " +
                    std::to_string(line) + ": each minimum bound must be <= its maximum bound.");
            }

            // attenuation calculation
            h_alphas[row] = calculateAttenuation(
                conductivity, par.eps_2, par.f0, par.eps_0, par.lam
            );
        }
    );
}

__host__ void loadRxWindowPositions(FILE* file,
                                    const int ns,
                                    float* h_rx_window_positions) {
    
    // make sure everything is valid
    if (ns <= 0 || !h_rx_window_positions) {
        throw std::invalid_argument("Rx window positions require a positive source count and output array.");
    }

    readDataRows(
        file, ns, "Rx window file", ",", 
        [&](const auto& fields, int row, int line) {
            // read fields
            requireFieldCount(fields, 1, "Rx window file", line);
            // parse window position
            h_rx_window_positions[row] = parseFiniteFloat(
                fields[0], "Rx window file", line, 1
            );
        }
    );
}





__host__ void loadGainFile(FILE* file, const int ns,
                           float* h_gRefl, float* h_gRefr) {
    
    // ensure everything is valid
    if (ns <= 0 || !h_gRefl || !h_gRefr) {
        throw std::invalid_argument("Gain file requires a positive source count and output arrays.");
    }

    readDataRows(
        file, ns, "Gain file", ",",
        [&](const auto& fields, int row, int line) {
            // check field count
            requireFieldCount(fields, 2, "Gain file", line);
            // parse gain values
            h_gRefl[row] = parseFiniteFloat(fields[0], "Gain file", line, 1);
            h_gRefr[row] = parseFiniteFloat(fields[1], "Gain file", line, 2);
        }
    );
}


// ------------------------------------------------------------------------------------------------
// FILE WRITING

// namespace for file writing utilities
namespace {

    // write a single floating point sample
    void writeSample(FILE* file, float value) {
        if (std::fprintf(file, "%e\n", value) < 0){
            const int writeErr = errno ? errno : EIO;
            throw std::system_error(
                writeErr, std::generic_category(), "Failed to write floating point sample."
            );
        }
    }

    // write a single complex sample
    void writeSample(FILE* file, cuFloatComplex value) {
        if (std::fprintf(file, "%e %e\n", cuCrealf(value), cuCimagf(value)) < 0) {
            const int writeErr = errno ? errno : EIO;
            throw std::system_error(
                writeErr, std::generic_category(), "Failed to write complex sample."
            );
        }
    }

    // save device array to a text file
    // supports floats and cuFloatComplex
    template<typename T>
    void saveDeviceArrayToFile(const char* filename, const T* d_data, int count) {
        
        // validate input arguments
        if (filename == nullptr || d_data == nullptr || count <= 0){
            throw std::invalid_argument(
                "saveDeviceArrayToFile: filename, device, pointer and positive sample count are required."
            );
        }

        // allocate host memory
        const size_t bytes = static_cast<size_t>(count) * sizeof(T);
        
        std::unique_ptr<T, decltype(&std::free)> h_data(
            static_cast<T*>(std::malloc(bytes)), &std::free
        );

        if (!h_data) {throw std::bad_alloc();}

        // copy device to host
        const cudaError_t status = cudaMemcpy(
            h_data.get(), d_data, bytes, cudaMemcpyDeviceToHost
        );
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(
                "saveDeviceArrayToFile: cudaMemcpy failed:"
            ) + cudaGetErrorString(status));
        }

        // open output file
        errno = 0;
        std::unique_ptr<FILE, decltype(&std::fclose)> out(
            std::fopen(filename, "w"), &std::fclose
        );
        if (!out) {
            const int openErr = errno ? errno : EIO;
            throw std::system_error(openErr, std::generic_category(), 
                std::string("Count not open output file '") + filename + "'"
            );
        }

        // write all samples
        for (int i = 0; i < count; ++i) {
            errno = 0;
            writeSample(out.get(), h_data.get()[i]);
        }

        // close and check for errors
        errno = 0;
        if (std::fclose(out.release()) != 0) {
            const int closeErr = errno ? errno : EIO;
            throw std::system_error(closeErr, std::generic_category(),
                std::string("Failed to close output file '") + filename + "'"
            );
        }
    }

} // namespace

// save a complex waveform to a file
__host__ void saveSignalToFile(const char* filename, cuFloatComplex* d_sig, int nr) {
    saveDeviceArrayToFile(filename, d_sig, nr);
}

// save a float waveform to a file
__host__ void saveFloatsToFile(const char* filename, float* d_sig, int nr) {
    saveDeviceArrayToFile(filename, d_sig, nr);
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


// ------------------------------------------------------------------------------------------------
// DIRECTORY CLEANUP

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