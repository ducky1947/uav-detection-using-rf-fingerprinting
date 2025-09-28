"""
UAV Detection Project - IQ Signal Analysis
This script analyzes .iq files containing Bluetooth, WiFi signals and noise
to create spectrograms and distinguish various networks.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
from scipy.fft import fft, fftfreq, fftshift
import pandas as pd
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class IQSignalAnalyzer:
    def __init__(self, sample_rate=20e6):  # Default 20 MHz sampling rate
        self.sample_rate = sample_rate
        self.data = None
        self.filename = None
        
    def load_iq_file(self, filepath, dtype=np.complex64):
        """
        Load IQ data from file. Common formats:
        - Complex float32 (8 bytes per sample)
        - Complex int16 (4 bytes per sample)
        """
        self.filename = Path(filepath).name
        try:
            # Try loading as complex float32 first
            self.data = np.fromfile(filepath, dtype=dtype)
            print(f"Loaded {len(self.data)} samples from {self.filename}")
            print(f"Data type: {self.data.dtype}")
            print(f"Duration: {len(self.data) / self.sample_rate:.2f} seconds")
            return True
        except Exception as e:
            print(f"Error loading file: {e}")
            return False
    
    def plot_time_domain(self, start_sample=0, num_samples=10000):
        """Plot time domain representation of I and Q components"""
        if self.data is None:
            print("No data loaded. Please load an IQ file first.")
            return
        
        end_sample = min(start_sample + num_samples, len(self.data))
        samples = self.data[start_sample:end_sample]
        time_axis = np.arange(len(samples)) / self.sample_rate + start_sample / self.sample_rate
        
        plt.figure(figsize=(15, 8))
        
        # I component
        plt.subplot(3, 1, 1)
        plt.plot(time_axis * 1000, samples.real, 'b-', linewidth=0.5)
        plt.title(f'I Component - {self.filename}')
        plt.ylabel('Amplitude')
        plt.grid(True)
        
        # Q component
        plt.subplot(3, 1, 2)
        plt.plot(time_axis * 1000, samples.imag, 'r-', linewidth=0.5)
        plt.title('Q Component')
        plt.ylabel('Amplitude')
        plt.grid(True)
        
        # Magnitude
        plt.subplot(3, 1, 3)
        plt.plot(time_axis * 1000, np.abs(samples), 'g-', linewidth=0.5)
        plt.title('Magnitude')
        plt.xlabel('Time (ms)')
        plt.ylabel('Amplitude')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def create_spectrogram(self, nperseg=2048, overlap=0.5, start_sample=0, duration_seconds=None):
        """Create and display spectrogram"""
        if self.data is None:
            print("No data loaded. Please load an IQ file first.")
            return
        
        # Calculate sample range
        if duration_seconds is None:
            end_sample = len(self.data)
        else:
            end_sample = min(start_sample + int(duration_seconds * self.sample_rate), len(self.data))
        
        samples = self.data[start_sample:end_sample]
        
        # Calculate spectrogram
        noverlap = int(nperseg * overlap)
        frequencies, times, Sxx = signal.spectrogram(
            samples, 
            fs=self.sample_rate, 
            nperseg=nperseg, 
            noverlap=noverlap,
            return_onesided=False
        )
        
        # Shift frequencies for proper display
        frequencies = fftshift(frequencies)
        Sxx = fftshift(Sxx, axes=0)
        
        # Convert to dB
        Sxx_dB = 10 * np.log10(Sxx + 1e-12)
        
        plt.figure(figsize=(15, 10))
        
        # Main spectrogram
        plt.subplot(2, 1, 1)
        plt.pcolormesh(times, frequencies/1e6, Sxx_dB, shading='gouraud', cmap='viridis')
        plt.colorbar(label='Power (dB)')
        plt.ylabel('Frequency (MHz)')
        plt.title(f'Spectrogram - {self.filename}')
        plt.grid(True, alpha=0.3)
        
        # Power spectral density
        plt.subplot(2, 1, 2)
        psd = np.mean(Sxx_dB, axis=1)
        plt.plot(frequencies/1e6, psd)
        plt.ylabel('Power (dB)')
        plt.xlabel('Frequency (MHz)')
        plt.title('Average Power Spectral Density')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        return frequencies, times, Sxx_dB
    
    def identify_signal_bands(self, frequencies, psd, threshold_db=-60):
        """
        Identify potential signal bands based on power levels
        """
        # Find peaks above threshold
        peaks, properties = signal.find_peaks(psd, height=threshold_db, distance=50)
        
        # Common frequency bands
        wifi_bands = [
            (2400e6, 2485e6, "WiFi 2.4GHz"),
            (5150e6, 5350e6, "WiFi 5GHz Lower"),
            (5470e6, 5725e6, "WiFi 5GHz Middle"),
            (5725e6, 5875e6, "WiFi 5GHz Upper")
        ]
        
        bluetooth_bands = [
            (2400e6, 2485e6, "Bluetooth 2.4GHz")
        ]
        
        drone_bands = [
            (900e6, 928e6, "ISM 900MHz"),
            (2400e6, 2485e6, "ISM 2.4GHz"),
            (5725e6, 5875e6, "ISM 5.8GHz")
        ]
        
        print("\n=== Signal Analysis ===")
        print(f"Detected {len(peaks)} significant peaks above {threshold_db} dB")
        
        detected_signals = []
        for peak_idx in peaks:
            freq_hz = frequencies[peak_idx]
            power_db = psd[peak_idx]
            
            # Check which bands this frequency belongs to
            band_info = []
            for start_freq, end_freq, band_name in wifi_bands + bluetooth_bands + drone_bands:
                if start_freq <= freq_hz <= end_freq:
                    band_info.append(band_name)
            
            detected_signals.append({
                'frequency_mhz': freq_hz / 1e6,
                'power_db': power_db,
                'possible_bands': band_info
            })
            
            print(f"Peak at {freq_hz/1e6:.1f} MHz: {power_db:.1f} dB - {', '.join(band_info) if band_info else 'Unknown'}")
        
        return detected_signals
    
    def analyze_signal_characteristics(self, start_sample=0, duration_seconds=1.0):
        """Analyze signal characteristics for classification"""
        if self.data is None:
            print("No data loaded. Please load an IQ file first.")
            return
        
        end_sample = min(start_sample + int(duration_seconds * self.sample_rate), len(self.data))
        samples = self.data[start_sample:end_sample]
        
        # Basic statistics
        mean_power = np.mean(np.abs(samples)**2)
        peak_power = np.max(np.abs(samples)**2)
        rms_power = np.sqrt(mean_power)
        
        # Spectral characteristics
        fft_data = fft(samples)
        freqs = fftfreq(len(samples), 1/self.sample_rate)
        power_spectrum = np.abs(fft_data)**2
        
        # Bandwidth estimation (3dB bandwidth)
        max_power = np.max(power_spectrum)
        threshold_3db = max_power / 2
        above_threshold = power_spectrum > threshold_3db
        bandwidth = np.sum(above_threshold) * self.sample_rate / len(samples)
        
        print(f"\n=== Signal Characteristics ===")
        print(f"Mean Power: {10*np.log10(mean_power + 1e-12):.2f} dB")
        print(f"Peak Power: {10*np.log10(peak_power + 1e-12):.2f} dB")
        print(f"RMS Power: {10*np.log10(rms_power**2 + 1e-12):.2f} dB")
        print(f"Estimated Bandwidth: {bandwidth/1e6:.2f} MHz")
        
        return {
            'mean_power_db': 10*np.log10(mean_power + 1e-12),
            'peak_power_db': 10*np.log10(peak_power + 1e-12),
            'rms_power_db': 10*np.log10(rms_power**2 + 1e-12),
            'bandwidth_mhz': bandwidth/1e6
        }
    
    def compare_signals(self, other_analyzer):
        """Compare two IQ signal files"""
        if self.data is None or other_analyzer.data is None:
            print("Both analyzers need loaded data for comparison")
            return
        
        # Analyze both signals
        print(f"\n=== Comparing {self.filename} vs {other_analyzer.filename} ===")
        
        # Get basic characteristics
        char1 = self.analyze_signal_characteristics()
        char2 = other_analyzer.analyze_signal_characteristics()
        
        # Create comparison plot
        plt.figure(figsize=(15, 8))
        
        # Sample both signals for comparison
        samples1 = self.data[:min(100000, len(self.data))]
        samples2 = other_analyzer.data[:min(100000, len(other_analyzer.data))]
        
        # Power spectral density comparison
        f1, psd1 = signal.welch(samples1, fs=self.sample_rate, nperseg=2048)
        f2, psd2 = signal.welch(samples2, fs=other_analyzer.sample_rate, nperseg=2048)
        
        plt.subplot(2, 1, 1)
        plt.semilogy(f1/1e6, psd1, label=self.filename, alpha=0.7)
        plt.semilogy(f2/1e6, psd2, label=other_analyzer.filename, alpha=0.7)
        plt.xlabel('Frequency (MHz)')
        plt.ylabel('Power Spectral Density')
        plt.title('Power Spectral Density Comparison')
        plt.legend()
        plt.grid(True)
        
        # Magnitude comparison (time domain)
        plt.subplot(2, 1, 2)
        time1 = np.arange(len(samples1[:10000])) / self.sample_rate * 1000
        time2 = np.arange(len(samples2[:10000])) / other_analyzer.sample_rate * 1000
        
        plt.plot(time1, np.abs(samples1[:10000]), label=self.filename, alpha=0.7)
        plt.plot(time2, np.abs(samples2[:10000]), label=other_analyzer.filename, alpha=0.7)
        plt.xlabel('Time (ms)')
        plt.ylabel('Magnitude')
        plt.title('Time Domain Magnitude Comparison')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()


def main():
    """Main analysis function"""
    print("=== UAV Detection - IQ Signal Analysis ===")
    print("Available .iq files in current directory:")
    
    # List available IQ files
    iq_files = list(Path('.').glob('*.iq'))
    for i, file in enumerate(iq_files):
        print(f"{i+1}. {file.name}")
    
    if not iq_files:
        print("No .iq files found in current directory")
        return
    
    # Initialize analyzers for each file
    analyzers = []
    for iq_file in iq_files:
        analyzer = IQSignalAnalyzer(sample_rate=20e6)  # Adjust sample rate as needed
        if analyzer.load_iq_file(iq_file):
            analyzers.append(analyzer)
    
    if not analyzers:
        print("No files could be loaded successfully")
        return
    
    # Analyze each file
    for i, analyzer in enumerate(analyzers):
        print(f"\n{'='*50}")
        print(f"Analyzing file {i+1}: {analyzer.filename}")
        print(f"{'='*50}")
        
        # Create spectrogram
        frequencies, times, spectrogram_db = analyzer.create_spectrogram(duration_seconds=5.0)
        
        # Analyze signal characteristics
        characteristics = analyzer.analyze_signal_characteristics()
        
        # Identify signal bands
        psd = np.mean(spectrogram_db, axis=1)
        detected_signals = analyzer.identify_signal_bands(frequencies, psd)
    
    # Compare signals if we have multiple files
    if len(analyzers) > 1:
        print(f"\n{'='*50}")
        print("Comparing signals between files")
        print(f"{'='*50}")
        analyzers[0].compare_signals(analyzers[1])


if __name__ == "__main__":
    main()
