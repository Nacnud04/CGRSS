# Change Log

## v0.1.2
- Check argument count before accessing input parameters
- Provided --help
- Provided --version
- Added clear descriptions of invalid or missing command line argument
- Added nonzero exit codes for invalid inputs
- Can choose to overwrite simulated traces with --overwrite
- Can choose a span of traces to simulate with --start and --end
- Checks parsed input values for targets, facets, and sources
- Rejects files with an invalid entry count
- Detection of empty input files
- Checks if file opening fails
- Corrected CPU and GPU memory utilization
- Validation of input parameters
- Major refactor of `src/CUDA/file_io.cu`

## v0.1.1
- Added CHANGELOG.md
- Compile using cmake
- Added preconfigured compilation modes
- Updated requirements
- Improved installation instructions and procedure
- Aligned git, Zenodo and citation information

## v0.1.0
- Added surface ensemble simulation to extract coherent and incoherent component.
- Added citation information.