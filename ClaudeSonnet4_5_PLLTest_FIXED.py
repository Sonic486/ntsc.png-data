import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from dataclasses import dataclass
from typing import Tuple
from PIL import Image
import matplotlib.gridspec as gridspec

# Attempt to import numba for acceleration
try:
    from numba import njit
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    print("Numba not available; PLL will run as regular Python.")
    # Create a no-op decorator if numba is not available
    def njit(func):
        return func

@dataclass
class PLLConfig:
    """Configuration parameters for PLL simulation"""
    fs: float = 100e6  # Sampling frequency (Hz)
    fc: float = 10e6   # Carrier frequency (Hz)
    fm_bandwidth: float = 8e6  # FM bandwidth (Hz)
    duration: float = 0.002  # Simulation duration (seconds)
    

class PIFilterPLL:
    """Wrapper class for Numba-compiled PLL"""
    
    def __init__(self, kp: float, ki: float, fc: float, fs: float):
        self.kp = kp
        self.ki = ki
        self.fc = fc
        self.fs = fs
        self.dt = 1.0 / fs
        self.phase = 0.0
        self.frequency_offset = 0.0
        self.integrator = 0.0
        
    def step(self, phase_error: float) -> Tuple[float, float]:
        self.phase, self.frequency_offset, self.integrator = _pi_pll_step(
            phase_error, self.phase, self.frequency_offset, self.integrator,
            self.kp, self.ki, self.fc, self.fs, self.dt
        )
        return self.phase, self.frequency_offset


@njit
def _pi_pll_step(phase_error: float, phase: float, frequency_offset: float, 
                 integrator: float, kp: float, ki: float, fc: float, 
                 fs: float, dt: float) -> Tuple[float, float, float]:
    """Compiled inner loop for PI PLL"""
    integrator += phase_error * dt
    freq_correction = kp * phase_error + ki * integrator
    frequency_offset = freq_correction / (2.0 * np.pi)
    phase += 2.0 * np.pi * (fc + frequency_offset) * dt
    phase = np.mod(phase, 2.0 * np.pi)
    return phase, frequency_offset, integrator


class KalmanFilterPLL:
    """PLL with Kalman filter loop filter"""
    
    def __init__(self, fc: float, fs: float, process_noise: float, 
                 measurement_noise: float):
        """
        Args:
            fc: Carrier frequency (Hz)
            fs: Sampling frequency (Hz)
            process_noise: Process noise variance (models VCO drift)
            measurement_noise: Measurement noise variance (models phase detector noise)
        """
        self.fc = fc
        self.fs = fs
        self.dt = 1.0 / fs
        self.phase = 0.0
        
        # State vector: [phase_offset, frequency_offset]
        self.state = np.array([0.0, 0.0], dtype=np.float64)
        
        # State covariance matrix - original values restored for stability at low CNR
        # Original (phase: 100, freq: (5MHz)²) provides better convergence across CNR range
        self.P = np.array([[100.0, 0.0],
                          [0.0, (2.0 * np.pi * 5e6)**2]], dtype=np.float64)
        
        # State transition matrix
        self.F = np.array([[1.0, 2.0 * np.pi * self.dt],
                          [0.0, 1.0]], dtype=np.float64)
        
        # Process noise covariance
        self.Q = np.array([
            [process_noise * self.dt**3 / 3.0, process_noise * self.dt**2 / 2.0],
            [process_noise * self.dt**2 / 2.0, process_noise * self.dt]
        ], dtype=np.float64)
        
        # Measurement matrix (measure phase only)
        self.H = np.array([[1.0, 0.0]], dtype=np.float64)
        
        # Measurement noise covariance
        self.R = np.array([[measurement_noise]], dtype=np.float64)
        
    def step(self, measured_phase: float) -> Tuple[float, float]:
        """
        Process one sample through the Kalman filter
        
        Args:
            measured_phase: Phase measurement from input signal (radians)
            
        Returns:
            Tuple of (estimated_phase, estimated_frequency_offset in Hz)
        """
        self.phase, self.state, self.P = _kalman_pll_step(
            measured_phase, self.phase, self.state.copy(), self.P.copy(),
            self.F, self.Q, self.H, self.R, self.fc, self.dt
        )
        return self.phase, self.state[1]


@njit
def _kalman_pll_step(measured_phase: float, phase: float, state: np.ndarray,
                     P: np.ndarray, F: np.ndarray, Q: np.ndarray, 
                     H: np.ndarray, R: np.ndarray, fc: float, 
                     dt: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compiled Kalman filter step for PLL
    
    Args:
        measured_phase: Measured phase from phase detector (radians)
        phase: Current NCO phase accumulator (radians)
        state: State vector [phase_offset, frequency_offset]
        P: State covariance matrix (2x2)
        F: State transition matrix (2x2)
        Q: Process noise covariance (2x2)
        H: Measurement matrix (1x2)
        R: Measurement noise covariance (1x1)
        fc: Carrier frequency (Hz)
        dt: Sample period (seconds)
        
    Returns:
        Tuple of (updated_phase, updated_state, updated_P)
    """
    
    # ========== PREDICTION STEP ==========
    # Predict state: x_pred = F @ x
    state_pred = F @ state
    
    # Predict covariance: P_pred = F @ P @ F.T + Q
    P_pred = F @ P @ F.T + Q
    
    # ========== NCO UPDATE ==========
    # Update NCO phase with carrier frequency
    phase = phase + 2.0 * np.pi * fc * dt
    phase = np.mod(phase, 2.0 * np.pi)
    
    # ========== MEASUREMENT UPDATE ==========
    # Predicted measurement: z_pred = h @ x_pred + phase_nco
    predicted_phase = phase + state_pred[0]
    
    # Innovation (measurement residual): y = z - z_pred
    y = measured_phase - predicted_phase
    
    # Wrap phase error to [-pi, pi] for circular phase
    y = np.arctan2(np.sin(y), np.cos(y))
    
    # Innovation covariance: S = H @ P_pred @ H.T + R
    S = H @ P_pred @ H.T + R
    S_scalar = S[0, 0]
    
    # Kalman gain: K = P_pred @ H.T @ inv(S)
    K = (P_pred @ H.T) / S_scalar
    
    # State update: x = x_pred + K @ y
    state_upd = state_pred + K.flatten() * y
    
    # ========== COVARIANCE UPDATE (Joseph Form) ==========
    # Joseph form: P = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ R @ K.T
    # This is numerically stable and maintains symmetry/positive-definiteness
    I_KH = np.eye(2) - K @ H
    P_upd = I_KH @ P_pred @ I_KH.T + (K @ R) @ K.T
    
    # ========== TOTAL PHASE ESTIMATE ==========
    # Total estimated phase = NCO phase + estimated phase offset
    total_phase = phase + state_upd[0]
    total_phase = np.mod(total_phase, 2.0 * np.pi)
    
    return total_phase, state_upd, P_upd




# NEW PLL implementation with smoothing and configurable parameters
if HAS_NUMBA:
    @numba.njit
    def _pll_core_numba(data, bw, beta, max_freq, w0, w1, w2):
        """Numba-accelerated core of the PLL."""
        phase_error = 0.0
        norm_freq_est = 0.0
        phase_est = 0.0
        vco = np.exp(1j * 1.0)
        lastlastPhase = 0.0
        lastPhase = 0.0
        
        NFE = np.zeros(data.shape[0])
        out = np.zeros(data.shape[0], dtype=np.complex128)
        
        for i in range(data.shape[0]):
            in_sig = data[i]
            
            # Phase detector
            phase_error = np.angle(in_sig * np.conjugate(vco))
            
            # PI filter
            norm_freq_est += bw * phase_error
            
            if norm_freq_est > max_freq:
                norm_freq_est = max_freq
            elif norm_freq_est < -max_freq:
                norm_freq_est = -max_freq
                
            phase_est += beta * phase_error + 2 * np.pi * norm_freq_est
            
            # Smoothing filter
            current_unsmoothed = phase_est
            phase_est = (w0 * current_unsmoothed + 
                         w1 * lastPhase + 
                         w2 * lastlastPhase)
            
            lastlastPhase = lastPhase
            lastPhase = phase_est
            
            # NCO
            vco = np.exp(1j * phase_est)
            
            NFE[i] = norm_freq_est
            out[i] = vco
        
        return NFE, out

# Pure Python fallback
def _pll_core_python(data, bw, beta, max_freq, w0, w1, w2):
    """Pure Python version (no numba)."""
    phase_error = 0.0
    norm_freq_est = 0.0
    phase_est = 0.0
    vco = np.exp(1j * 1.0)
    lastlastPhase = 0.0
    lastPhase = 0.0
    
    NFE = np.zeros(data.shape[0])
    out = np.zeros(data.shape[0], dtype=np.complex128)
    
    for i in range(data.shape[0]):
        in_sig = data[i]
        
        # Phase detector
        phase_error = np.angle(in_sig * np.conjugate(vco))
        
        # PI filter
        norm_freq_est += bw * phase_error
        
        if norm_freq_est > max_freq:
            norm_freq_est = max_freq
        elif norm_freq_est < -max_freq:
            norm_freq_est = -max_freq
            
        phase_est += beta * phase_error + 2 * np.pi * norm_freq_est
        
        # Smoothing filter
        current_unsmoothed = phase_est
        phase_est = (w0 * current_unsmoothed + 
                     w1 * lastPhase + 
                     w2 * lastlastPhase)
        
        lastlastPhase = lastPhase
        lastPhase = phase_est
        
        # NCO
        vco = np.exp(1j * phase_est)
        
        NFE[i] = norm_freq_est
        out[i] = vco
    
    return NFE, out

def PLL(data, bw=0.005, beta=0.7, max_freq=0.5, w0=0.20, w1=0.45, w2=0.35):
    """
    Configurable PLL with smoothing filter.
    
    Args:
        data: Input complex signal.
        bw: Loop bandwidth parameter (normalized frequency update gain).
        beta: Proportional gain.
        max_freq: Maximum allowed normalized frequency offset (cycles/sample).
        w0, w1, w2: Smoothing filter coefficients (must sum to 1).
    
    Returns:
        NFE: Normalized frequency estimate (cycles/sample).
        out: VCO output signal (complex).
    """
    if HAS_NUMBA:
        return _pll_core_numba(data, bw, beta, max_freq, w0, w1, w2)
    else:
        return _pll_core_python(data, bw, beta, max_freq, w0, w1, w2)

class VideoPLLWrapper:
    """Wrapper to make the new PLL compatible with simulate_pll interface."""
    def __init__(self, bw: float, beta: float, max_freq: float, 
                 fc: float, fs: float,
                 w0: float = 0.20, w1: float = 0.45, w2: float = 0.35):
        self.bw = bw
        self.beta = beta
        self.max_freq = max_freq
        self.fc = fc
        self.fs = fs
        self.w0 = w0
        self.w1 = w1
        self.w2 = w2
        self.phase = 0.0
        self.freq_offset = 0.0
        
    def process_batch(self, signal: np.ndarray):
        """Process entire signal at once."""
        NFE, vco_out = PLL(signal, self.bw, self.beta, self.max_freq,
                            self.w0, self.w1, self.w2)
        return NFE, vco_out

def load_and_prepare_image(image_path: str, target_samples: int):
    """
    Load image and convert to 1D modulating signal (like a video scan)
    
    Args:
        image_path: Path to image file
        target_samples: Number of samples to generate
        
    Returns:
        modulating_signal: 1D array of normalized pixel values
        img_shape: Tuple (height, width) of original image
        original_img: 2D array of original grayscale image (optional)
    """
    # Load image and convert to grayscale
    img = Image.open(image_path).convert('L')
    img_array = np.array(img)
    img_shape = img_array.shape
    
    print(f"Loaded image: {img_shape[0]}x{img_shape[1]} pixels")
    
    # Scan the image line by line (like raster scan)
    modulating_signal = img_array.flatten()
    
    # Normalize to [-1, 1]
    modulating_signal = modulating_signal.astype(float) / 255.0
    modulating_signal = 2 * modulating_signal - 1
    
    # Resample to target length
    if len(modulating_signal) != target_samples:
        from scipy.interpolate import interp1d
        x_old = np.linspace(0, 1, len(modulating_signal))
        x_new = np.linspace(0, 1, target_samples)
        interpolator = interp1d(x_old, modulating_signal, kind='linear')
        modulating_signal = interpolator(x_new)
    
    return modulating_signal, img_shape, img_array

def generate_fm_signal_from_image(config: PLLConfig, image_path: str, fm_deviation: float = 1e6):
    """
    Generate FM signal using image as modulating signal
    
    Args:
        config: PLL configuration
        image_path: Path to image file
        fm_deviation: Peak frequency deviation (Hz)
        
    Returns:
        Tuple of (time_array, fm_signal, modulating_signal, img_shape, original_img)
    """
    t = np.arange(0, config.duration, 1/config.fs)
    
    # Load and prepare image as modulating signal
    modulating, img_shape, original_img = load_and_prepare_image(image_path, len(t))
    
    # FM modulation: instantaneous frequency = fc + fm_dev * modulating
    # Phase is the integral of instantaneous frequency
    inst_freq = config.fc + fm_deviation * modulating
    phase = 2 * np.pi * np.cumsum(inst_freq) / config.fs
    
    # Complex FM signal
    fm_signal = np.exp(1j * phase)
    
    return t, fm_signal, modulating, img_shape, original_img

def add_noise(signal: np.ndarray, cnr_db: float) -> np.ndarray:
    """
    Add complex Gaussian noise to achieve desired CNR
    
    Args:
        signal: Input signal
        cnr_db: Carrier-to-Noise Ratio in dB
        
    Returns:
        Noisy signal
    """
    # Signal power
    signal_power = np.mean(np.abs(signal)**2)
    
    # Calculate noise power for desired CNR
    cnr_linear = 10**(cnr_db / 10)
    noise_power = signal_power / cnr_linear
    
    # Generate complex Gaussian noise
    noise_std = np.sqrt(noise_power / 2)  # Divide by 2 for I and Q components
    noise = noise_std * (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal)))
    
    return signal + noise

def phase_detector_conj(signal_sample: complex, nco_phase: float) -> float:
    """
    Phase detector using conjugate multiplication
    
    Args:
        signal_sample: Input complex signal sample
        nco_phase: NCO phase (radians)
        
    Returns:
        Phase error (radians), wrapped to [-π, π]
    """
    # VCO output
    vco = np.exp(1j * nco_phase)
    
    # Multiply input by conjugate of VCO
    product = signal_sample * np.conj(vco)
    
    # Phase error is the angle of the product
    phase_error = np.angle(product)
    
    return phase_error

def simulate_pll(signal: np.ndarray, pll, config: PLLConfig, true_freq_offset: np.ndarray = None) -> dict:
    """
    Simulate PLL tracking of signal using conjugate phase detector.
    
    Args:
        signal: Input signal
        pll: PLL object (PIFilterPLL, KalmanFilterPLL, or VideoPLLWrapper)
        config: Configuration
        true_freq_offset: True frequency offset from carrier (for error calculation)
        
    Returns:
        Dictionary containing phase errors, frequency estimates, etc.
    """
    n_samples = len(signal)
    
    # Check if this is the VideoPLL (batch processing)
    if isinstance(pll, VideoPLLWrapper):
        # Downconvert to baseband first: remove the carrier fc so the PLL
        # only needs to track the residual FM deviation (±4 MHz), not fc itself.
        n = np.arange(len(signal))
        baseband = signal * np.exp(-1j * 2.0 * np.pi * pll.fc / pll.fs * n)

        # Process baseband signal
        NFE, vco_out = pll.process_batch(baseband)

        # Derive instantaneous frequency from VCO phase derivative.
        # NFE (norm_freq_est) saturates with bw=0.5; the phase derivative
        # of the locked VCO is a far more accurate frequency estimate.
        vco_phase = np.unwrap(np.angle(vco_out))
        inst_freq_norm = np.diff(vco_phase) / (2.0 * np.pi)  # cycles/sample
        inst_freq_norm = np.append(inst_freq_norm, inst_freq_norm[-1])  # keep length
        freq_estimates = inst_freq_norm * pll.fs  # Hz (FM deviation)

        # Phase errors: compare original signal with upconverted VCO
        vco_upconverted = vco_out * np.exp(1j * 2.0 * np.pi * pll.fc / pll.fs * n)
        phase_errors = np.angle(signal * np.conj(vco_upconverted))
        nco_phases = np.angle(vco_upconverted)
        
    else:
        # Sample-by-sample processing
        phase_errors = np.zeros(n_samples)
        freq_estimates = np.zeros(n_samples)
        nco_phases = np.zeros(n_samples)
        
        for i in range(n_samples):
            # Always use conjugate phase detector
            if isinstance(pll, PIFilterPLL):
                # Phase detector: compare input with NCO
                phase_error = phase_detector_conj(signal[i], pll.phase)
                # Update PLL
                nco_phase, freq_est = pll.step(phase_error)
                
            else:  # KalmanFilterPLL
                # Kalman filter processes measured phase directly
                measured_phase = np.angle(signal[i])
                nco_phase, freq_est = pll.step(measured_phase)
                # Calculate phase error for tracking using conjugate detector
                phase_error = phase_detector_conj(signal[i], nco_phase)
            
            phase_errors[i] = phase_error
            freq_estimates[i] = freq_est
            nco_phases[i] = nco_phase
    
    # Calculate frequency tracking error if true frequency is provided
    if true_freq_offset is not None:
        freq_tracking_error = freq_estimates - true_freq_offset
        rms_freq_tracking_error = np.sqrt(np.mean(freq_tracking_error[1000:]**2))
    else:
        rms_freq_tracking_error = None
        freq_tracking_error = None
    
    return {
        'phase_errors': phase_errors,
        'freq_estimates': freq_estimates,
        'nco_phases': nco_phases,
        'rms_phase_error': np.sqrt(np.mean(phase_errors[1000:]**2)),  # Skip initial transient
        'rms_freq_error': np.sqrt(np.mean(freq_estimates[1000:]**2)),
        'rms_freq_tracking_error': rms_freq_tracking_error,
        'freq_tracking_error': freq_tracking_error
    }

def run_comparison(config: PLLConfig, cnr_levels: list, image_path: str = None):
    """
    Run comparison of PI and Kalman filter PLLs across CNR levels.
    Now only conjugate phase detector is used.
    
    Args:
        config: PLL configuration
        cnr_levels: List of CNR values in dB to test
        image_path: Path to image file for FM modulation (optional)
    """
    # Generate FM signal from image
    if image_path:
        print(f"Using image {image_path} for FM modulation")
        t, clean_signal, modulating, img_shape, original_img = generate_fm_signal_from_image(
            config, image_path, fm_deviation=config.fm_bandwidth/2)
    else:
        raise ValueError("Image path required for FM modulation")
    
    # Calculate true frequency offset from carrier
    true_freq_offset = modulating * (config.fm_bandwidth / 2)  # Hz
    true_freq_rms = np.sqrt(np.mean(true_freq_offset**2))
    
    # Storage for results - removed simple detector entries
    results = {
        'cnr': cnr_levels,
        'pi_rms_phase': [],
        'kalman_rms_phase': [],
        'video_rms_phase': [],
        'pi_rms_freq': [],
        'kalman_rms_freq': [],
        'video_rms_freq': [],
        'pi_freq_track_err': [],
        'kalman_freq_track_err': [],
        'video_freq_track_err': [],
    }
    
    print(f"\nSimulating PLLs at different CNR levels...")
    print(f"Signal parameters: fc={config.fc/1e6:.1f} MHz, FM deviation={config.fm_bandwidth/2/1e6:.1f} MHz")
    print(f"Duration: {config.duration*1000:.2f} ms, Samples: {len(t)}")
    print(f"True frequency RMS: {true_freq_rms/1e6:.3f} MHz")
    print(f"Image-modulated FM signal (NTSC-like)")
    print("-" * 70)
    
    for cnr_db in cnr_levels:
        print(f"\nCNR = {cnr_db} dB")
        
        # Add noise
        noisy_signal = add_noise(clean_signal, cnr_db)
        
        # PI Filter PLL - FINE-TUNED FOR WIDEBAND FM
        loop_bw = 2 * np.pi * 2e6  # 2 MHz loop bandwidth
        zeta = 1.0
        wn = loop_bw / (zeta + 1/(4*zeta))
        kp = 2 * zeta * wn
        ki = wn**2
        
        pi_pll = PIFilterPLL(kp=kp, ki=ki, fc=config.fc, fs=config.fs)
        pi_results = simulate_pll(noisy_signal, pi_pll, config, true_freq_offset=true_freq_offset)
        
        # Kalman Filter PLL - Conservative optimization
        # Process noise: 2.8 MHz (slight reduction from original 3.0 MHz)
        # Reverted to 2.9 MHz for better low-CNR stability
        process_noise = (2 * np.pi * 2.9e6)**2
        
        # Measurement noise scaled appropriately with CNR
        cnr_linear = 10**(cnr_db/10)
        measurement_noise = (2 * np.pi * 0.025)**2 / cnr_linear
        
        kalman_pll = KalmanFilterPLL(
            fc=config.fc, 
            fs=config.fs,
            process_noise=process_noise,
            measurement_noise=measurement_noise
        )
        kalman_results = simulate_pll(noisy_signal, kalman_pll, config, true_freq_offset=true_freq_offset)
        
        # User's new PLL (VideoPLL) - Keep original parameters as baseline
        # VideoPLL requires different frequency scaling, reverting to original
        video_pll = VideoPLLWrapper(
            bw=0.5,
            beta=0.7,
            max_freq=0.5,
            fc=config.fc,
            fs=config.fs,
            w0=0.20, w1=0.45, w2=0.35
        )
        video_results = simulate_pll(noisy_signal, video_pll, config, true_freq_offset=true_freq_offset)
        
        # Store results
        results['pi_rms_phase'].append(np.rad2deg(pi_results['rms_phase_error']))
        results['kalman_rms_phase'].append(np.rad2deg(kalman_results['rms_phase_error']))
        results['video_rms_phase'].append(np.rad2deg(video_results['rms_phase_error']))
        
        results['pi_rms_freq'].append(pi_results['rms_freq_error'] / 1e3)
        results['kalman_rms_freq'].append(kalman_results['rms_freq_error'] / 1e3)
        results['video_rms_freq'].append(video_results['rms_freq_error'] / 1e3)
        
        results['pi_freq_track_err'].append(pi_results['rms_freq_tracking_error'] / 1e3)
        results['kalman_freq_track_err'].append(kalman_results['rms_freq_tracking_error'] / 1e3)
        results['video_freq_track_err'].append(video_results['rms_freq_tracking_error'] / 1e3)
        
        print(f"  PI Filter     - Phase: {np.rad2deg(pi_results['rms_phase_error']):.2f}°, "
              f"Freq Track Error: {pi_results['rms_freq_tracking_error']/1e3:.2f} kHz")
        print(f"  Kalman Filter - Phase: {np.rad2deg(kalman_results['rms_phase_error']):.2f}°, "
              f"Freq Track Error: {kalman_results['rms_freq_tracking_error']/1e3:.2f} kHz")
        print(f"  VideoPLL      - Phase: {np.rad2deg(video_results['rms_phase_error']):.2f}°, "
              f"Freq Track Error: {video_results['rms_freq_tracking_error']/1e3:.2f} kHz")
        
        # For the first CNR, save detailed results for plotting
        if cnr_db == cnr_levels[0]:
            
            detailed_results = {
                't': t,
                'pi': pi_results,
                'kalman': kalman_results,
                'video': video_results,
                'cnr': cnr_db,
                'modulating': modulating,
                'true_freq_offset': true_freq_offset,
                'img_shape': img_shape,
                'original_img': original_img,
            }
    
    return results, detailed_results, signal

def reconstruct_image(freq_estimates, original_shape, fm_deviation, fs):
    """
    Convert frequency estimates back to an image.
    Assumes freq_estimates are in Hz.
    """
    # Estimated modulating signal = freq_estimates / fm_deviation
    mod_est = freq_estimates / fm_deviation
    # Clip to valid range (original was in [-1,1])
    mod_est = np.clip(mod_est, -1, 1)
    # Rescale to [0, 255]
    img_1d = ((mod_est + 1) / 2 * 255).astype(np.uint8)
    # Resample to original number of pixels
    from scipy.interpolate import interp1d
    x_old = np.linspace(0, 1, len(img_1d))
    x_new = np.linspace(0, 1, original_shape[0] * original_shape[1])
    interpolator = interp1d(x_old, img_1d, kind='linear', fill_value='extrapolate')
    img_resampled = interpolator(x_new)
    return img_resampled.reshape(original_shape)

def plot_results(results: dict, detailed_results: dict, config: PLLConfig):
    """
    Plot comparison results with new layout:
    - Top row: input image (cols 0‑1) and modulating signal (cols 2‑3)
    - Column 0 (first column), rows 1‑2: combined CNR plots (phase and freq) for all PLLs
    - Columns 1‑3 (indices 1,2,3): per‑PLL detailed views (reconstructed image,
      time‑domain errors, error histograms)
    """

    fig = plt.figure(figsize=(24, 30))
    gs = gridspec.GridSpec(6, 4, height_ratios=[1, 1, 1, 1, 1, 1],
                           width_ratios=[1, 1, 1, 1])

    t_ms = detailed_results['t'] * 1000

    # ========== Top row (index 0) ==========
    # Cols 0‑1: original input image
    ax_img = plt.subplot(gs[1, 0])
    ax_img.imshow(detailed_results['original_img'], cmap='gray')
    ax_img.set_title('Original Input Image', fontsize=14, fontweight='bold')
    ax_img.axis('off')

    # Cols 2‑3: ground truth modulating signal
    ax_mod = plt.subplot(gs[0, 0:4])
    ax_mod.plot(t_ms, detailed_results['modulating'], linewidth=0.5, color='blue')
    ax_mod.set_xlabel('Time (ms)', fontsize=12)
    ax_mod.set_ylabel('Amplitude', fontsize=12)
    ax_mod.set_title('Ground Truth Modulating Signal', fontsize=14, fontweight='bold')
    ax_mod.grid(True, alpha=0.3)
    ax_mod.set_ylim([-1.1, 1.1])

    # ========== Column 0 (first column), rows 1‑2: combined CNR plots ==========
    cnr_lin = 10**(np.array(results['cnr'])/10)
    theo_phase = (180/np.pi) / np.sqrt(2*cnr_lin)  # theoretical 1st‑order PLL

    # Row 1: Combined phase error
    ax_phase = plt.subplot(gs[2, 0])
    ax_phase.semilogy(results['cnr'], results['pi_rms_phase'], 'o-',
                      linewidth=2, markersize=8, label='PI Filter')
    ax_phase.semilogy(results['cnr'], results['kalman_rms_phase'], 's-',
                      linewidth=2, markersize=8, label='Kalman Filter', color='C2')
    ax_phase.semilogy(results['cnr'], results['video_rms_phase'], '^-',
                      linewidth=2, markersize=8, label='VideoPLL', color='red')
    ax_phase.semilogy(results['cnr'], theo_phase, 'k--', linewidth=2,
                      label='Theoretical')
    ax_phase.set_xlabel('CNR (dB)', fontsize=12)
    ax_phase.set_ylabel('RMS Phase Error (degrees)', fontsize=12)
    ax_phase.set_title('Phase Tracking: All PLLs', fontsize=14, fontweight='bold')
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend(fontsize=9, loc='upper right')

    # Row 2: Combined frequency tracking error
    ax_freq = plt.subplot(gs[3, 0])
    ax_freq.semilogy(results['cnr'], results['pi_freq_track_err'], 'o-',
                     linewidth=2, markersize=8, label='PI Filter')
    ax_freq.semilogy(results['cnr'], results['kalman_freq_track_err'], 's-',
                     linewidth=2, markersize=8, label='Kalman Filter', color='C2')
    ax_freq.semilogy(results['cnr'], results['video_freq_track_err'], '^-',
                     linewidth=2, markersize=8, label='VideoPLL', color='red')
    ax_freq.set_xlabel('CNR (dB)', fontsize=12)
    ax_freq.set_ylabel('RMS Freq Tracking Error (kHz)', fontsize=12)
    ax_freq.set_title('Frequency Error: All PLLs', fontsize=14, fontweight='bold')
    ax_freq.grid(True, alpha=0.3)
    ax_freq.legend(fontsize=9, loc='upper right')

    # Hide unused subplots in column 0, rows 3‑5
    for row in range(4, 6):
        ax = plt.subplot(gs[row, 0])
        ax.axis('off')

    # ========== Columns 1‑3 (indices 1,2,3): per‑PLL details ==========
    pll_names = ['PI Filter', 'Kalman Filter', 'VideoPLL']
    pll_keys = ['pi', 'kalman', 'video']
    colors = ['C0', 'C2', 'red']

    for col_idx, (name, key, color) in enumerate(zip(pll_names, pll_keys, colors), start=1):
        # Row 1: reconstructed image
        ax_rec = plt.subplot(gs[1, col_idx])
        freq_est = detailed_results[key]['freq_estimates']
        fm_dev = config.fm_bandwidth / 2
        img_rec = reconstruct_image(freq_est, detailed_results['img_shape'],
                                    fm_dev, config.fs)
        ax_rec.imshow(img_rec, cmap='gray')
        ax_rec.set_title(f'{name} Reconstructed', fontsize=14, fontweight='bold')
        ax_rec.axis('off')

        # Row 2: phase error time series
        ax_pe = plt.subplot(gs[2, col_idx])
        ax_pe.plot(t_ms, np.rad2deg(detailed_results[key]['phase_errors']),
                   linewidth=0.5, color=color)
        ax_pe.set_xlabel('Time (ms)', fontsize=12)
        ax_pe.set_ylabel('Phase Error (deg)', fontsize=12)
        ax_pe.set_title(f'{name} Phase Error', fontsize=14, fontweight='bold')
        ax_pe.grid(True, alpha=0.3)

        # Row 3: frequency tracking error time series
        ax_fe = plt.subplot(gs[3, col_idx])
        freq_err = detailed_results[key]['freq_tracking_error'] / 1e3  # kHz
        ax_fe.plot(t_ms, freq_err, linewidth=0.5, color=color)
        ax_fe.set_xlabel('Time (ms)', fontsize=12)
        ax_fe.set_ylabel('Freq Error (kHz)', fontsize=12)
        ax_fe.set_title(f'{name} Freq Tracking Error', fontsize=14, fontweight='bold')
        ax_fe.grid(True, alpha=0.3)

        # Row 4: phase error histogram
        ax_ph = plt.subplot(gs[4, col_idx])
        ax_ph.hist(np.rad2deg(detailed_results[key]['phase_errors']),
                   bins=50, density=True, alpha=0.7, color=color)
        ax_ph.set_xlabel('Phase Error (deg)', fontsize=12)
        ax_ph.set_ylabel('Density', fontsize=12)
        ax_ph.set_title(f'{name} Phase Error Dist.', fontsize=14, fontweight='bold')
        ax_ph.grid(True, alpha=0.3)

        # Row 5: frequency error histogram
        ax_fh = plt.subplot(gs[5, col_idx])
        ax_fh.hist(freq_err, bins=50, density=True, alpha=0.7, color=color)
        ax_fh.set_xlabel('Freq Error (kHz)', fontsize=12)
        ax_fh.set_ylabel('Density', fontsize=12)
        ax_fh.set_title(f'{name} Freq Error Dist.', fontsize=14, fontweight='bold')
        ax_fh.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('pll_comparison_final.png', dpi=300, bbox_inches='tight')
    print("\n" + "="*70)
    print("Final plot saved to: pll_comparison_final.png")
    print("="*70)

    return fig

if __name__ == "__main__":
    # Configuration
    config = PLLConfig(
        fs=100e6,         # 100 MHz sampling rate
        fc=10e6,          # 10 MHz carrier
        fm_bandwidth=8e6, # 8 MHz FM bandwidth (±4 MHz deviation)
        duration=0.001    # 1 ms simulation
    )
    
    # CNR levels to test
    cnr_levels = [20, 15, 12, 10, 8, 6, 4, 3, 2, 1]
    
    # Image path
    image_path = 'ntsc2.png'
    
    # Run simulation
    np.random.seed(42)  # For reproducibility
    results, detailed_results, noisy_signal = run_comparison(config, cnr_levels, image_path)
    
    # Plot results
    plot_results(results, detailed_results, config)
    
    print("\nSimulation complete!")