/******************************************************************************
 * File:        radar_kernels.cu
 * Author:      Duncan Byrne
 * Institution: Univeristy of Colorado Boulder
 * Department:  Aerospace Engineering Sciences
 * Email:       duncan.byrne@colorado.edu
 * Date:        2025-11-07
 *
 * Description:
 *    File providing CUDA functions relevant to radar signal generation
 *
 * Contents:

 *    - rerad_funct:   Device function for target reradiation behavior
 *    - reradiate_index: Device function for target reradiatiacted signals
 *    - genReflPhasor: Kernel to generate reflection phasors
 *    - genRefrPhasor: Kernel to generate refraction phasors
 *    - genPhasorTrace: Function to bin phasors into range bins
 *    - genChirp: Kernel to generate chirp signal
 *    - genCenteredChirp: Kernel to generate a centered chirp signal
 *    - genCenteredChirpPadded: Kernel to generate padded centered chirp
 *    - realToComplex: Kernel to convert real signal to complex
 *    - complexPointwiseMul: Kernel for pointwise complex multiplication
 *    - scaleComplex: Kernel to scale complex array
 *    - convolvePhasorChirp: Function to convolve phasor with chirp using FFT (circular)
 *    - convolvePhasorChirpLinear: Same as above but linear convolution.
 *
 * Usage:
 *    #include "radar_kernels.cu"
 * 
 * Notes:
 *   - Requires CUDA toolkit with cuComplex and cuFFT libraries.
 *
 ******************************************************************************/

#include "radar_kernels.cuh"

// -- TARGET RERADIATION FUNCTIONS ---
// 0 = return all energy (corner reflector)
// 1 = specular reflector (1 degree boxcar)

// this function returns a scalar proportional to the amount of energy reradiated
// by the target from an inbound ray
__device__ float rerad_funct(int funcnum, float th1, float th2){
    if (funcnum == 0) {
        return 1;
    } else if (funcnum == 1) {
        if (th1 * (180/pi) < 1) {
            return 1;
        } else {return 0;}
    } else if (funcnum == 2) {
        if (th1 * (180/pi) < 0.5) {
            return 1;
        } else {return 0;}
    } else if (funcnum == 3) {
        if (th1 * (pi/180) < 3) {
            return 1;
        } else {return 0;}
    } else if (funcnum == 4) {
        float sigma = (pi/180);
        float center = 0;
        return expf(-0.5*pow((th1-center), 2)/(sigma*sigma));
    } else {
        return 1;
    }
}

__device__ int reradiate_index(int id0)
 {
    // placeholder for future redistribution of energy
    return id0;
 }


__global__ void combineRadarSignals(cuFloatComplex* refl_sig, cuFloatComplex* refr_sig,
                                    cuFloatComplex* total_sig, int nr) {

    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {

        total_sig[ir] = cuCaddf(refl_sig[ir], refr_sig[ir]);

    }
}


__global__ void genRefrPhasor(cuFloatComplex* refr_phasor, short* refr_rbs,
                              float* d_fRfrSR, float* d_fRefrEI, float* d_fRefrEO, 
                              float* d_Targetth, float* d_Ttd, int target_fun,
                              float P, float G, float lam, float fs, int nfacets,
                              float rst, float dr, int nr, float c, float c2) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < nfacets) {

        // get total slant ranged
        int id1 = reradiate_index(id);
        float sltrng = (d_fRfrSR[id] + d_fRfrSR[id1]) * 0.5f;

        // compute reradiation constant based on target reradiation function,
        // the radar equation, and other losses in fReflEI and fReflEO
        float reradConst = rerad_funct(target_fun, d_Targetth[id], d_Targetth[id1]) * d_fRefrEI[id] * d_fRefrEO[id1];
              reradConst = reradConst * radarEq(P, G, fs, lam, sltrng, nfacets);

        // compute slant range equivalent time
        float rngt = (sltrng - d_Ttd[id]) + d_Ttd[id] * (c / c2);

        // evaluate the phasor exponent
        float phase = (4.0f * 3.14159265f / lam) * rngt;
        
        // exponentiate
        float c, s;
        sincosf(phase, &s, &c);
        cuFloatComplex phasor = make_cuFloatComplex(c, s);

        // scale by the coefficient
        refr_phasor[id] = cuCmulf(phasor, make_cuFloatComplex(reradConst, 0.0f));

        // compute the best range bin based on slant range
        short bin = (short)((rngt - rst) / dr);

        // if bin is out of range, set to bin 0, and zero the phasor
        if ((bin < 0) || (bin >= nr)) {
            bin = 0;
            refr_phasor[id] = make_cuFloatComplex(0.0f, 0.0f);
        }

        // move bin into array
        refr_rbs[id] = bin;
        
    }

}

void genPhasorTrace(cuFloatComplex* d_phasorTrace,
                    short* d_rbs, cuFloatComplex* d_phasors,
                    int nfacets, int nr){

    // turn pointers into thrust pointers
    thrust::device_ptr<short> keys_begin(d_rbs);
    thrust::device_ptr<short> keys_end(d_rbs + nfacets);
    thrust::device_ptr<cuFloatComplex> vals_begin(d_phasors);

    // create temporary buffers for sorted values and keys
    thrust::device_vector<short> sorted_keys(keys_begin, keys_end);
    thrust::device_vector<cuFloatComplex> sorted_vals(vals_begin, vals_begin + nfacets);

    // SORT BY KEY (EQUAL RANGE BINS CONSECUTIVE)
    thrust::sort_by_key(sorted_keys.begin(), sorted_keys.end(), sorted_vals.begin());

    // REDUCE BY KEY (SUM VALUES WITHIN EQUAL RANGE BINS)
    thrust::device_vector<short> unique_keys(nfacets);
    thrust::device_vector<cuFloatComplex> reduced_vals(nfacets);

    auto new_end = thrust::reduce_by_key(
        sorted_keys.begin(), sorted_keys.end(),
        sorted_vals.begin(),
        unique_keys.begin(),
        reduced_vals.begin(),
        thrust::equal_to<short>(),
        cuComplexAdd()
    );

    size_t num_unique = new_end.first - unique_keys.begin();

    // SCATTER REDUCED VALUES INTO OUTPUT PHASOR TRACE
    thrust::device_ptr<cuFloatComplex> output_begin(d_phasorTrace);
    thrust::fill(output_begin, output_begin + nr, make_cuFloatComplex(0.0f, 0.0f));

    // scatter reduced results into output array (phasor trace)
    thrust::scatter(
        reduced_vals.begin(), reduced_vals.begin() + num_unique,
        unique_keys.begin(), output_begin
    );

}


void genPhasorTraceAsync(cuFloatComplex* d_phasorTrace,
                         short* d_rbs,
                         cuFloatComplex* d_phasors,
                         int nfacets, int nr,
                         cudaStream_t st)
{
    thrust::device_ptr<short> keys_begin(d_rbs);
    thrust::device_ptr<short> keys_end(d_rbs + nfacets);
    thrust::device_ptr<cuFloatComplex> vals_begin(d_phasors);

    thrust::device_vector<short> sorted_keys(nfacets);
    thrust::device_vector<cuFloatComplex> sorted_vals(nfacets);

    thrust::copy(thrust::cuda::par.on(st), keys_begin, keys_end, sorted_keys.begin());
    thrust::copy(thrust::cuda::par.on(st), vals_begin, vals_begin + nfacets, sorted_vals.begin());

    thrust::sort_by_key(thrust::cuda::par.on(st),
                        sorted_keys.begin(), sorted_keys.end(),
                        sorted_vals.begin());

    thrust::device_vector<short> unique_keys(nfacets);
    thrust::device_vector<cuFloatComplex> reduced_vals(nfacets);

    auto new_end = thrust::reduce_by_key(thrust::cuda::par.on(st),
                                         sorted_keys.begin(), sorted_keys.end(),
                                         sorted_vals.begin(),
                                         unique_keys.begin(),
                                         reduced_vals.begin(),
                                         thrust::equal_to<short>(),
                                         cuComplexAdd());

    size_t num_unique = new_end.first - unique_keys.begin();

    thrust::fill(thrust::cuda::par.on(st),
                 thrust::device_pointer_cast(d_phasorTrace),
                 thrust::device_pointer_cast(d_phasorTrace) + nr,
                 make_cuFloatComplex(0.0f, 0.0f));

    thrust::scatter(thrust::cuda::par.on(st),
                    reduced_vals.begin(), reduced_vals.begin() + num_unique,
                    unique_keys.begin(),
                    thrust::device_pointer_cast(d_phasorTrace));
}



__device__ float chirp(float cen, float offset, float rng_res) {
    return sinc((cen + offset) / rng_res);
}

__global__ void genChirp(float* d_chirp, float rst, float dr, int nr, float range_res){

    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {

        float r = rst + ir * dr;
        float chirp_cen = rst;
        d_chirp[ir] = sinc((r-chirp_cen)/range_res);
        d_chirp[ir] += sinc((r-(rst + nr * dr))/range_res);

    }

}


__global__ void genCenteredChirp(float* d_chirp, float rst, float dr, int nr, float range_res){

    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {

        float r = rst + ir * dr;
        float chirp_cen = rst + (nr / 2) * dr;

        d_chirp[ir] = sinc((r - chirp_cen) / range_res);

    }
}


// Generate a centered chirp inside a padded buffer of length paddedNr.
// The chirp's nominal center corresponds to the center of an unpadded
// kernel of length `nr` (chirp center at rst + (nr/2)*dr). We place that
// center at index `kernel_center = nr/2` inside the padded buffer so that
// downstream extraction (starting at kernel_center) matches the original
// "same" extraction convention used by convolvePhasorChirpLinear.
__global__ void genCenteredChirpPadded(float* d_chirp, float dr, int nr, int paddedNr, float range_res){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < paddedNr) {

        int kernel_center = nr / 2; // where the original kernel center sits in the padded buffer

        // offset (in bins) from the chirp center for this padded index
        float offset_bins = (float)(i - kernel_center);
        float offset_range = offset_bins * dr;

        d_chirp[i] = sinc(offset_range / range_res);
        
    }
}


// Elementwise add: dest += src  (both length N)
__global__ void addComplexArrays(cuFloatComplex* dest, const cuFloatComplex* src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        atomicAdd(&dest[i].x, src[i].x);
        atomicAdd(&dest[i].y, src[i].y);
    }
}


// ---------------------------------------------------------------------------
// Coherent / incoherent output support
// ---------------------------------------------------------------------------

// d[i] = d[i]^2 (real array, in place). Turns the range-compression chirp into
// a power kernel, so that conv(power trace, chirp^2) = sum_i |a_i * chirp|^2.
__global__ void squareReal(float* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= d[i];
}

// Convert the two (bin, bin+1) amplitude phasors of each facet into two power
// entries (real, stored in .x). The facet power (m0+m1)^2 is split between the
// two bins in the same ratio as the amplitude weights, so it is conserved for
// any fractional bin position. Phase is discarded: this is the power of an
// individual scatterer.
__global__ void phasorsToPower(cuFloatComplex* d_pow, const cuFloatComplex* d_ph, int nfacets) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < nfacets) {
        float m0 = cuCabsf(d_ph[2 * id]);
        float m1 = cuCabsf(d_ph[2 * id + 1]);
        float m  = m0 + m1;
        d_pow[2 * id]     = make_cuFloatComplex(m0 * m, 0.0f);
        d_pow[2 * id + 1] = make_cuFloatComplex(m1 * m, 0.0f);
    }
}

// Elementwise: dest.x += |src|^2  (incoherent / power addition of one scatterer)
__global__ void addPowerArrays(cuFloatComplex* dest, const cuFloatComplex* src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        atomicAdd(&dest[i].x, src[i].x * src[i].x + src[i].y * src[i].y);
    }
}

// Final output: out.x = coherent power, out.y = incoherent power
//   P_total = |sum of all scatterer fields|^2   (what the sim returned before)
//   P_inc   = sum of |individual scatterer field|^2
//   P_coh   = P_total - P_inc  (interference / cross terms)
__global__ void combineCohInc(const cuFloatComplex* refl_sig, const cuFloatComplex* refr_sig,
                              const cuFloatComplex* refl_inc, const cuFloatComplex* refr_inc,
                              cuFloatComplex* out, int nr) {
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {
        float re = refl_sig[ir].x + refr_sig[ir].x;
        float im = refl_sig[ir].y + refr_sig[ir].y;
        float P_tot = re * re + im * im;
        float P_inc = refl_inc[ir].x + refr_inc[ir].x;
        out[ir] = make_cuFloatComplex(P_tot - P_inc, P_inc);
    }
}


void convolvePhasorChirp(cuFloatComplex* d_phasorTrace, float* d_chirp, 
                         cuFloatComplex* d_sig, int nr) {

    // Allocate device memory for complex version of chirp
    cuFloatComplex* d_chirpComplex;
    cudaMalloc(&d_chirpComplex, sizeof(cuFloatComplex) * nr);

    // Convert real chirp to complex
    int threads = 256;
    int blocks = (nr + threads - 1) / threads;
    realToComplex<<<blocks, threads>>>(d_chirp, d_chirpComplex, nr);

    // Copy phasor trace to output buffer (d_sig)
    cudaMemcpy(d_sig, d_phasorTrace, sizeof(cuFloatComplex) * nr, cudaMemcpyDeviceToDevice);

    // Create FFT plan
    cufftHandle plan;
    cufftPlan1d(&plan, nr, CUFFT_C2C, 1);

    // Forward FFT
    cufftExecC2C(plan, d_sig, d_sig, CUFFT_FORWARD);
    cufftExecC2C(plan, d_chirpComplex, d_chirpComplex, CUFFT_FORWARD);

    // Multiply in frequency domain
    complexPointwiseMul<<<blocks, threads>>>(d_sig, d_chirpComplex, nr);

    // Inverse FFT
    cufftExecC2C(plan, d_sig, d_sig, CUFFT_INVERSE);

    // Normalize by array length
    float scale = 1.0f / nr;
    scaleComplex<<<blocks, threads>>>(d_sig, nr, scale);

    // Cleanup
    cufftDestroy(plan);
    cudaFree(d_chirpComplex);
}

void convolvePhasorChirpLinear(cuFloatComplex* d_phasorTrace, float* d_chirp,
                               cuFloatComplex* d_sig, int nr, SimulationParameters par, 
			       const char* argv[], int is, int it) {

    // zero padded size for linear convolution
    int paddedNr = 2 * nr;            

    // allocate device memory for padded complex chirp and phasor
    cuFloatComplex* d_PADchirp;
    cuFloatComplex* d_PADphasor;
    cudaMalloc(&d_PADchirp, sizeof(cuFloatComplex) * paddedNr);
    cudaMalloc(&d_PADphasor, sizeof(cuFloatComplex) * paddedNr);

    // zero fill both padded arrays
    cudaMemset(d_PADchirp, 0, sizeof(cuFloatComplex) * paddedNr);
    cudaMemset(d_PADphasor, 0, sizeof(cuFloatComplex) * paddedNr);

    // move phasor into padded array at beginning (indices 0..nr-1)
    cudaMemcpy(d_PADphasor, d_phasorTrace, sizeof(cuFloatComplex) * nr, cudaMemcpyDeviceToDevice);

    // formulate cuda stream
    cudaStream_t s;
    cudaStreamCreate(&s);
    
    // convert chirp (real) -> complex directly into the padded chirp buffer.
    // Here we expect `d_chirp` to already contain the padded chirp of length
    // `paddedNr` (for the linear convolution path we generate a 2*nr chirp).
    int threads = 256;
    int blocks = (paddedNr + threads - 1) / threads;
    // convert the padded real chirp directly into the padded complex buffer
    realToComplex<<<blocks, threads, 0, s>>>(d_chirp, d_PADchirp, paddedNr);

    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) printf("CUDA error before FFT: %s\n", cudaGetErrorString(ce));

    // create FFT plan for padded length
    cufftHandle plan;
    cufftResult r1 = cufftPlan1d(&plan, paddedNr, CUFFT_C2C, 1);
    if (r1 != CUFFT_SUCCESS) printf("cufftPlan1d failed: %d\n", r1);

    cufftSetStream(plan, s);

    // forward FFTs
    cufftResult r2 = cufftExecC2C(plan, d_PADphasor, d_PADphasor, CUFFT_FORWARD);
    if (r2 != CUFFT_SUCCESS) printf("cufftExecC2C phasor forward failed: %d\n", r2);
    
    cufftResult r3 =  cufftExecC2C(plan, d_PADchirp,  d_PADchirp,  CUFFT_FORWARD);
    if (r3 != CUFFT_SUCCESS) printf("cufftExecC2C chirp forward failed: %d\n", r3);

    if (par.debug_surface) {
        char* sPad_filename = (char*)malloc(64 * sizeof(char));
        sprintf(sPad_filename, "%s/sPad_s%06d_t%02d.txt", argv[4], is, it);
        saveSignalToFile(sPad_filename, d_PADphasor, paddedNr);
        free(sPad_filename);

        char* kPad_filename = (char*)malloc(64 * sizeof(char));
        sprintf(kPad_filename, "%s/kPad_s%06d_t%02d.txt", argv[4], is, it);
        saveSignalToFile(kPad_filename, d_PADchirp, paddedNr);
        free(kPad_filename);
    }

    // multiply in frequency domain
    blocks = (paddedNr + threads - 1) / threads;
    complexPointwiseMul<<<blocks, threads, 0, s>>>(d_PADphasor, d_PADchirp, paddedNr);

    if (par.debug_surface) {
        char* mPad_filename = (char*)malloc(64 * sizeof(char));
        sprintf(mPad_filename, "%s/mPad_s%06d_t%02d.txt", argv[4], is, it);
        saveSignalToFile(mPad_filename, d_PADphasor, paddedNr);
        free(mPad_filename);
    }

    // inverse FFT
    cufftExecC2C(plan, d_PADphasor, d_PADphasor, CUFFT_INVERSE);

    // normalize by padded length
    float scale = 1.0f / paddedNr;
    scaleComplex<<<blocks, threads, 0, s>>>(d_PADphasor, paddedNr, scale);

    cudaStreamSynchronize(s);

    // linear convolution result lives in d_PADphasor[0 .. 2*nr-2].
    // to return "same"-mode (length nr) aligned with the original phasor,
    // extract nr samples starting at kernel_center which matches where we
    // generated/centered the chirp above.
    int kernel_center = nr / 2; // floor

    // copy the centered 'same' portion back to d_sig
    cudaMemcpy(d_sig, d_PADphasor + kernel_center, sizeof(cuFloatComplex) * nr, cudaMemcpyDeviceToDevice);

    // cleanup
    cufftDestroy(plan);
    cudaStreamDestroy(s);
    cudaFree(d_PADchirp);
    cudaFree(d_PADphasor);
}


void convolvePhasorChirpLinearAsync(cuFloatComplex* d_phasorTrace, float* d_chirp,
                                    cuFloatComplex* d_sig, int nr, SimulationParameters par,
                                    const char* argv[], int is, int it,
                                    cudaStream_t s)
{
    int paddedNr = 2 * nr;

    cuFloatComplex* d_PADchirp;
    cuFloatComplex* d_PADphasor;

    cudaMallocAsync(&d_PADchirp,  sizeof(cuFloatComplex) * paddedNr, s);
    cudaMallocAsync(&d_PADphasor,  sizeof(cuFloatComplex) * paddedNr, s);

    cudaMemsetAsync(d_PADchirp, 0, sizeof(cuFloatComplex) * paddedNr, s);
    cudaMemsetAsync(d_PADphasor, 0, sizeof(cuFloatComplex) * paddedNr, s);

    cudaMemcpyAsync(d_PADphasor, d_phasorTrace,
                    sizeof(cuFloatComplex) * nr,
                    cudaMemcpyDeviceToDevice, s);

    int threads = 256;
    int blocks = (paddedNr + threads - 1) / threads;

    realToComplex<<<blocks, threads, 0, s>>>(d_chirp, d_PADchirp, paddedNr);

    cufftHandle plan;
    cufftPlan1d(&plan, paddedNr, CUFFT_C2C, 1);
    cufftSetStream(plan, s);

    cufftExecC2C(plan, d_PADphasor, d_PADphasor, CUFFT_FORWARD);
    cufftExecC2C(plan, d_PADchirp,  d_PADchirp,  CUFFT_FORWARD);

    complexPointwiseMul<<<blocks, threads, 0, s>>>(d_PADphasor, d_PADchirp, paddedNr);

    cufftExecC2C(plan, d_PADphasor, d_PADphasor, CUFFT_INVERSE);

    float scale = 1.0f / paddedNr;
    scaleComplex<<<blocks, threads, 0, s>>>(d_PADphasor, paddedNr, scale);

    int kernel_center = nr / 2;
    cudaMemcpyAsync(d_sig, d_PADphasor + kernel_center,
                    sizeof(cuFloatComplex) * nr,
                    cudaMemcpyDeviceToDevice, s);

    cufftDestroy(plan);
    cudaFreeAsync(d_PADchirp, s);
    cudaFreeAsync(d_PADphasor, s);
}





// reradiation pattern for hertzian dipole
__device__ float hertz_dipole(float th) {
    return 1.5 * powf(sinf(th), 2);
}

// directivity pattern for facet
__device__ float facet_G(float th, float ph,  
                                  float lam, float fs){

    float piLlam = (pi * fs) / lam;

    // np.sinc(((r) / lam) * np.sin(ph) * np.cos(th))
    float sinc1 = sinc(piLlam * sinGPU(th) * cosGPU(ph));
    // np.sinc(((r) / lam) * np.sin(ph) * np.sin(th))
    float sinc2 = sinc(piLlam * sinGPU(th) * sinGPU(ph));

    // combine all together
    // note it is squared to convert from field strength to power
    float D_normalized = pow(sinc1 * sinc2, 2);

    // maximum directivity
    float D_max = (4 * pi * fs * fs) / (lam * lam);

    return D_normalized * D_max;

}


// phasor from range
__device__ cuFloatComplex phasor(float r, float lam) {
    float phase = -(2.0f * 3.14159265f / lam) * r;
    float c, s;
    sincosf(phase, &s, &c);
    return make_cuFloatComplex(c, s);
}

// random phasor (incoherent)
__device__ cuFloatComplex randomPhasor(int seed) {

    // if seed is 0 use a new random seed
    if (seed == 0) {
        seed = clock64(); // use clock as a source of variability
    }

    // simple hash function to generate a pseudo-random number from the seed
    unsigned int x = seed;
    x ^= x >> 13;
    x ^= x << 17;
    x ^= x >> 5;

    // convert to float in [0, 1)
    float randVal = (x & 0xFFFFFF) / (float)(0x1000000);

    // map to [0, 2*pi)
    float phase = randVal * 2.0f * 3.14159265f;

    float c, s;
    sincosf(phase, &s, &c);
    return make_cuFloatComplex(c, s);
}

// function to generate surface phasor trace
__global__ void surfacePT(cuFloatComplex* d_refl_P, short* d_refl_rbs, float* d_Ith, float* d_Iph, float* d_Itd,
                          float* d_fReflE, SimulationParameters par, int nfacets) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < nfacets) {
        
        // facet gain in inbound direction
        float G_fct = facet_G(d_Ith[id], d_Iph[id], par.lam, par.fs);

        // FRIIS inward
        float Pfacet = friis(par.P, par.Grefr_lin, G_fct, par.lam, d_Itd[id]);

        // FRIIS outward
        float Psrc   = friis(Pfacet, G_fct, par.Grefr_lin, par.lam, d_Itd[id]);

        // account for losses
        if (!par.lossless) {
            Psrc = Psrc * d_fReflE[id];
        }

        // get range bin location
        short bin = (short)((d_Itd[id] - par.rst) / par.dr);
        float bin_float = ((d_Itd[id] - par.rst) / par.dr) - (int)bin;

        // evaluate phasor
        cuFloatComplex phasor_val;
        if (par.incoherent) {
            phasor_val = randomPhasor(0);
        } else {
            phasor_val = phasor(2 * d_Itd[id], par.lam);
        }

        // atomic add into range bin
        if ((bin < 0) || (bin >= par.nr)) {
            // out of range, do nothing
        } else {
            // if within range take phasor and multiply by power contribution
            cuFloatComplex contrib = cuCmulf(phasor_val, make_cuFloatComplex(sqrtf(Psrc), 0.0f));
            // add contribution into starting range bin
            d_refl_P[2 * id]   = make_cuFloatComplex(contrib.x * (1.0f - bin_float), contrib.y * (1.0f - bin_float));
            d_refl_rbs[2 * id] = bin;
            // add remaining contribution into adjcacent range bin
            d_refl_P[(2 * id) + 1]   = make_cuFloatComplex(contrib.x * bin_float, contrib.y * bin_float);
            d_refl_rbs[(2 * id) + 1] = bin + 1;
        }

    }

}

// this function sums input ray weights to get current the target
__global__ void accumulateTarget(cuFloatComplex* d_refr_P, short* d_refr_rbs, 
                                 float* d_Ith, float* d_Iph, float* d_Itd,
                                 float* d_Tth, float* d_Tph, float* d_Ttd, 
                                 float* d_Rth,
                                 float* d_Tarth, float* d_fRefrEI, float* d_fRfrSR, 
                                 float* d_fx, float* d_fy, float* d_fz, 
                                 SimulationParameters par, int nfacets) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < nfacets) {
        
        // find the gain in the inbound ray direction
        float G_dipole = facet_G(d_Tarth[id], d_Tph[id], par.lam, par.target_size);

        float n = sqrtf(par.eps_2);

        // Surface step
        float G_fct = facet_G(d_Ith[id], d_Iph[id], par.lam, par.fs);
        //float G_fin = G_fct;
        float Pray   = friis(par.P, par.Grefr_lin, G_fct, par.lam, d_Itd[id]);

        // Subsurface step
        G_fct = facet_G(d_Tth[id], d_Tph[id], par.lam, par.fs);
        //float G_fout = G_fct;
        Pray = friis(Pray, G_fct, G_dipole, par.lam, d_Ttd[id]);

        // account for losses
        if (!par.lossless) {
            Pray = Pray * d_fRefrEI[id];
        }

        // identify exact range bin to add into
        // note that this is all halved b/c one way propagation into the subsurface
        float rngt = d_Itd[id] + d_Ttd[id] * n;
        short bin = (short)((rngt - par.rst) / par.dr);
        float bin_float = ((rngt - par.rst) / par.dr) - (int)bin;

        // atomic add into range bin
        if ((bin < 0) || (bin >= par.nr)) {
            // out of range, do nothing
        } else {
            // if within range take phasor and multiply by power contribution
            cuFloatComplex contrib = cuCmulf(phasor(rngt, par.lam), make_cuFloatComplex(sqrtf(Pray * n), 0.0f));
            // add contribution into starting range bin
            d_refr_P[2 * id]   = make_cuFloatComplex(contrib.x * (1.0f - bin_float), contrib.y * (1.0f - bin_float));
            d_refr_rbs[2 * id] = bin;
            // add remaining contribution into adjcacent range bin
            d_refr_P[(2 * id) + 1]   = make_cuFloatComplex(contrib.x * bin_float, contrib.y * bin_float);
            d_refr_rbs[(2 * id) + 1] = bin + 1;
        }

    }

}


// radiate target outward and compute power received at source
__global__ void radiateTarget(cuFloatComplex* d_refr_P, short* d_refr_rbs, 
                              float* d_Ith, float* d_Iph, float* d_Itd,
                              float* d_Tth, float* d_Tph, float* d_Ttd,
                              float* d_Rth,
                              float* d_Tarth, float* d_fRefrEO, float* d_fRfrSR, 
                              SimulationParameters par, int nfacets) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < nfacets) {

        // NOTE: All power is normalized to 1 watt, as convolution with the inward 
        //       phasor trace will scale the final signal by the reradiated power.
        //       So [W] -> [.], [W/m^2] -> [1/m^2]

        // --- TARGET -> FACET ---
        
        float G_dipole = facet_G(d_Tarth[id], d_Tph[id], par.lam, par.target_size);

        float n = sqrtf(par.eps_2);

        // Surface step
        float G_fct = facet_G(d_Ith[id], d_Iph[id], par.lam, par.fs);
        float Pray   = friis(1, par.Grefr_lin, G_fct, par.lam, d_Itd[id]);

        // Subsurface step
        G_fct = facet_G(d_Tth[id], d_Tph[id], par.lam, par.fs);
        Pray = friis(Pray, G_fct, G_dipole, par.lam, d_Ttd[id]);

        // losses
        if (!par.lossless) {
            Pray = Pray * d_fRefrEO[id];
        }

        // identify exact range bin to add into
        // note that this is all halved b/c one way propagation into the subsurface
        float rngt = d_Itd[id] + d_Ttd[id] * n;
        short bin = (short)((rngt - par.rst) / par.dr);
        float bin_float = ((rngt - par.rst) / par.dr) - (int)bin;

        // atomic add into range bin
        if ((bin < 0) || (bin >= par.nr)) {
            // out of range, do nothing
        } else {
            // if within range take phasor and multiply by power contribution
            cuFloatComplex contrib = cuCmulf(phasor(rngt - (par.lam / 2.0f), par.lam), make_cuFloatComplex(sqrtf(Pray * n), 0.0f));
            // add contribution into starting range bin
            d_refr_P[2 * id]   = make_cuFloatComplex(contrib.x * (1.0f - bin_float), contrib.y * (1.0f - bin_float));
            d_refr_rbs[2 * id] = bin;
            // add remaining contribution into adjcacent range bin
            d_refr_P[(2 * id) + 1]   = make_cuFloatComplex(contrib.x * bin_float, contrib.y * bin_float);
            d_refr_rbs[(2 * id) + 1] = bin + 1;
        }

    }

}


__global__ void evaluateSubsurface(cuFloatComplex* signal,
                                   float* d_Ith, float* d_Iph, float* d_Itd,
                                   float* d_Tth, float* d_Tph, float* d_Ttd,
                                   float* d_Rth, float* d_Tarth, float* d_fRefrEO,
                                   float* d_fRfrSR, SimulationParameters par, int nfacets) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < nfacets) {

        float n = sqrtf(par.eps_2);

        // SOURCE -> FACET
        float G_fct = facet_G(d_Ith[id], d_Iph[id], par.lam, par.fs);
        float Pray  = friis(par.P, par.Grefr_lin, G_fct, par.lam, d_Itd[id]);

        // FACET -> TARGET
        float G_T   = facet_G(d_Tarth[id], d_Tph[id], par.lam, par.fs);
        G_fct       = facet_G(d_Tth[id], d_Tph[id], par.lam, par.fs);
        Pray        = friis(Pray, G_fct, G_T, par.lam, d_Ttd[id]);

        // TARGET -> FACET
        Pray        = friis(Pray, G_T, G_fct, par.lam, d_Ttd[id]);

        // FACET -> SOURCE
        Pray        = friis(Pray, G_fct, par.Grefr_lin, par.lam, d_Itd[id]);

        // FIND APPROPRIATE RANGE BIN
        float rngt = d_Itd[id] + d_Ttd[id] * n;
        short bin  = (short)((rngt - par.rst) / par.dr);  
        float bin_float = ((rngt - par.rst) / par.dr) - (int)bin;
        
        int rng_win = 20; 

        // iterate over range bins within the evaluation range bin window
        for (int bid = -1*rng_win; bid < rng_win; bid++) {
            // atomic add into range bin
            if ((bin + bid < 0) || (bin + bid >= par.nr)) {
                // out of range, do nothing
            } else {
                // evaluate and fill in with chirp
                float mag = sqrtf(Pray * n) * chirp(rngt, bid * par.dr, par.rng_res);
                // evaluate phasor
                cuFloatComplex phsr = phasor(2 * rngt, par.lam);
                cuFloatComplex Cmag = cuCmulf(phsr, make_cuFloatComplex(mag, 0.0f));
                // combine and put into range bin
                atomicAdd(&(signal[bin + bid].x), Cmag.x);
                atomicAdd(&(signal[bin + bid].y), Cmag.y);
            }
        }
    }

}
