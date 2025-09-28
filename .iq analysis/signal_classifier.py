"""
Advanced Signal Classifier for UAV Detection
Classifies signals as WiFi, Bluetooth, Drone Control, or Noise based on spectral characteristics
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq, fftshift
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
from signal_config import SIGNAL_BANDS, SIGNAL_CHARACTERISTICS, DETECTION_THRESHOLDS

class SignalClassifier:
    def __init__(self, sample_rate=20e6):
        self.sample_rate = sample_rate
        self.features = None
        self.classifications = None
        
    def extract_features(self, iq_data, segment_duration=0.1):
        """
        Extract features from IQ data for classification
        """
        segment_samples = int(segment_duration * self.sample_rate)
        num_segments = len(iq_data) // segment_samples
        
        features = []
        
        for i in range(num_segments):
            start_idx = i * segment_samples
            end_idx = (i + 1) * segment_samples
            segment = iq_data[start_idx:end_idx]
            
            # Time domain features
            mean_power = np.mean(np.abs(segment)**2)
            peak_power = np.max(np.abs(segment)**2)
            variance = np.var(np.abs(segment))
            
            # Frequency domain features
            fft_data = fft(segment)
            freqs = fftfreq(len(segment), 1/self.sample_rate)
            power_spectrum = np.abs(fft_data)**2
            
            # Spectral features
            spectral_centroid = np.sum(freqs * power_spectrum) / np.sum(power_spectrum)
            spectral_bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid)**2) * power_spectrum) / np.sum(power_spectrum))
            spectral_rolloff = self._calculate_spectral_rolloff(freqs, power_spectrum)
            
            # Peak analysis
            peaks, _ = signal.find_peaks(power_spectrum, height=np.max(power_spectrum) * 0.1)
            num_peaks = len(peaks)
            
            # Bandwidth estimation
            bandwidth = self._estimate_bandwidth(power_spectrum, freqs)
            
            features.append([
                10 * np.log10(mean_power + 1e-12),  # Mean power (dB)
                10 * np.log10(peak_power + 1e-12),   # Peak power (dB)
                10 * np.log10(variance + 1e-12),     # Variance (dB)
                spectral_centroid / 1e6,             # Spectral centroid (MHz)
                spectral_bandwidth / 1e6,            # Spectral bandwidth (MHz)
                spectral_rolloff / 1e6,              # Spectral rolloff (MHz)
                num_peaks,                           # Number of spectral peaks
                bandwidth / 1e6,                     # Estimated bandwidth (MHz)
                np.std(np.diff(np.angle(segment)))   # Phase noise
            ])
        
        self.features = np.array(features)
        return self.features
    
    def _calculate_spectral_rolloff(self, freqs, power_spectrum, rolloff_percent=0.85):
        """Calculate spectral rolloff frequency"""
        total_energy = np.sum(power_spectrum)
        cumulative_energy = np.cumsum(power_spectrum)
        rolloff_idx = np.where(cumulative_energy >= rolloff_percent * total_energy)[0]
        
        if len(rolloff_idx) > 0:
            return abs(freqs[rolloff_idx[0]])
        else:
            return abs(freqs[-1])
    
    def _estimate_bandwidth(self, power_spectrum, freqs, threshold_db=-3):
        """Estimate 3dB bandwidth"""
        max_power = np.max(power_spectrum)
        threshold = max_power * (10**(threshold_db/10))
        above_threshold = power_spectrum > threshold
        
        if np.any(above_threshold):
            bandwidth_bins = np.sum(above_threshold)
            freq_resolution = abs(freqs[1] - freqs[0])
            return bandwidth_bins * freq_resolution
        else:
            return 0
    
    def classify_signals(self, features=None):
        """
        Classify signals using rule-based approach and clustering
        """
        if features is None:
            features = self.features
        
        if features is None:
            print("No features available. Run extract_features first.")
            return None
        
        classifications = []
        
        for feature_vector in features:
            mean_power, peak_power, variance, centroid, bandwidth, rolloff, num_peaks, est_bandwidth, phase_noise = feature_vector
            
            # Rule-based classification
            signal_type = self._rule_based_classification(feature_vector)
            
            # Confidence scoring
            confidence = self._calculate_confidence(feature_vector, signal_type)
            
            classifications.append({
                'signal_type': signal_type,
                'confidence': confidence,
                'features': {
                    'mean_power_db': mean_power,
                    'peak_power_db': peak_power,
                    'bandwidth_mhz': est_bandwidth,
                    'spectral_centroid_mhz': centroid,
                    'num_peaks': num_peaks,
                    'phase_noise': phase_noise
                }
            })
        
        self.classifications = classifications
        return classifications
    
    def _rule_based_classification(self, features):
        """Rule-based signal classification"""
        mean_power, peak_power, variance, centroid, bandwidth, rolloff, num_peaks, est_bandwidth, phase_noise = features
        
        # Noise detection (low power, high variance)
        if mean_power < DETECTION_THRESHOLDS['noise_floor_db'] and phase_noise > 1.0:
            return 'noise'
        
        # WiFi characteristics: wide bandwidth, continuous signal
        if est_bandwidth > 15 and mean_power > DETECTION_THRESHOLDS['signal_threshold_db']:
            if 2400 <= centroid <= 2485 or 5150 <= centroid <= 5875:
                return 'wifi'
        
        # Bluetooth characteristics: narrow bandwidth, frequency hopping
        if 1 <= est_bandwidth <= 5 and 2400 <= centroid <= 2485:
            if phase_noise > 0.5:  # Frequency hopping creates phase noise
                return 'bluetooth'
        
        # Drone control: moderate bandwidth, specific frequency ranges
        if 0.5 <= est_bandwidth <= 10:
            if (2400 <= centroid <= 2485) or (5725 <= centroid <= 5875) or (902 <= centroid <= 928):
                if mean_power > DETECTION_THRESHOLDS['signal_threshold_db']:
                    return 'drone_control'
        
        # Default to unknown
        return 'unknown'
    
    def _calculate_confidence(self, features, signal_type):
        """Calculate classification confidence"""
        mean_power, peak_power, variance, centroid, bandwidth, rolloff, num_peaks, est_bandwidth, phase_noise = features
        
        confidence = 0.5  # Base confidence
        
        # Adjust based on signal characteristics
        if signal_type == 'wifi':
            if 15 <= est_bandwidth <= 80:  # Typical WiFi bandwidth
                confidence += 0.3
            if mean_power > -50:  # Strong signal
                confidence += 0.2
        
        elif signal_type == 'bluetooth':
            if 1 <= est_bandwidth <= 2:  # Bluetooth channel width
                confidence += 0.3
            if phase_noise > 0.5:  # Frequency hopping indicator
                confidence += 0.2
        
        elif signal_type == 'drone_control':
            if 0.5 <= est_bandwidth <= 5:  # Typical drone control bandwidth
                confidence += 0.3
            if mean_power > -40:  # Strong control signal
                confidence += 0.2
        
        elif signal_type == 'noise':
            if mean_power < -70:  # Very low power
                confidence += 0.3
            if phase_noise > 1.0:  # High randomness
                confidence += 0.2
        
        return min(confidence, 1.0)
    
    def plot_classification_results(self):
        """Plot classification results"""
        if self.classifications is None:
            print("No classifications available. Run classify_signals first.")
            return
        
        # Extract data for plotting
        signal_types = [c['signal_type'] for c in self.classifications]
        confidences = [c['confidence'] for c in self.classifications]
        bandwidths = [c['features']['bandwidth_mhz'] for c in self.classifications]
        powers = [c['features']['mean_power_db'] for c in self.classifications]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Signal type distribution
        unique_types, counts = np.unique(signal_types, return_counts=True)
        ax1.bar(unique_types, counts)
        ax1.set_title('Signal Type Distribution')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Confidence distribution
        ax2.hist(confidences, bins=20, alpha=0.7)
        ax2.set_title('Classification Confidence Distribution')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Count')
        
        # Bandwidth vs Power scatter plot
        colors = {'wifi': 'blue', 'bluetooth': 'red', 'drone_control': 'green', 'noise': 'gray', 'unknown': 'black'}
        for signal_type in unique_types:
            mask = np.array(signal_types) == signal_type
            ax3.scatter(np.array(bandwidths)[mask], np.array(powers)[mask], 
                       c=colors.get(signal_type, 'purple'), label=signal_type, alpha=0.6)
        ax3.set_xlabel('Bandwidth (MHz)')
        ax3.set_ylabel('Power (dB)')
        ax3.set_title('Power vs Bandwidth by Signal Type')
        ax3.legend()
        ax3.grid(True)
        
        # Feature correlation heatmap
        feature_names = ['Mean Power', 'Bandwidth', 'Centroid', 'Peaks', 'Phase Noise']
        feature_matrix = np.array([
            powers,
            bandwidths,
            [c['features']['spectral_centroid_mhz'] for c in self.classifications],
            [c['features']['num_peaks'] for c in self.classifications],
            [c['features']['phase_noise'] for c in self.classifications]
        ])
        
        correlation_matrix = np.corrcoef(feature_matrix)
        im = ax4.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        ax4.set_xticks(range(len(feature_names)))
        ax4.set_yticks(range(len(feature_names)))
        ax4.set_xticklabels(feature_names, rotation=45)
        ax4.set_yticklabels(feature_names)
        ax4.set_title('Feature Correlation Matrix')
        
        # Add colorbar
        plt.colorbar(im, ax=ax4)
        
        plt.tight_layout()
        plt.show()
    
    def generate_report(self):
        """Generate a detailed classification report"""
        if self.classifications is None:
            print("No classifications available. Run classify_signals first.")
            return
        
        # Count signal types
        signal_counts = {}
        confidence_sum = {}
        
        for classification in self.classifications:
            signal_type = classification['signal_type']
            confidence = classification['confidence']
            
            if signal_type not in signal_counts:
                signal_counts[signal_type] = 0
                confidence_sum[signal_type] = 0
            
            signal_counts[signal_type] += 1
            confidence_sum[signal_type] += confidence
        
        print("\n" + "="*60)
        print("SIGNAL CLASSIFICATION REPORT")
        print("="*60)
        
        total_segments = len(self.classifications)
        
        for signal_type, count in signal_counts.items():
            avg_confidence = confidence_sum[signal_type] / count
            percentage = (count / total_segments) * 100
            
            print(f"\n{signal_type.upper()}:")
            print(f"  Segments detected: {count} ({percentage:.1f}%)")
            print(f"  Average confidence: {avg_confidence:.2f}")
            
            # Add interpretation
            if signal_type == 'wifi':
                print(f"  Interpretation: WiFi activity detected - likely from access points or devices")
            elif signal_type == 'bluetooth':
                print(f"  Interpretation: Bluetooth activity - frequency hopping pattern detected")
            elif signal_type == 'drone_control':
                print(f"  Interpretation: Potential UAV control signals detected")
            elif signal_type == 'noise':
                print(f"  Interpretation: Background noise or weak signals")
            elif signal_type == 'unknown':
                print(f"  Interpretation: Unclassified signals - may need further analysis")
        
        # Recommendations
        print(f"\n" + "="*60)
        print("RECOMMENDATIONS:")
        print("="*60)
        
        if 'drone_control' in signal_counts:
            print("• UAV activity detected - consider deeper analysis of control protocols")
            print("• Monitor frequency patterns for flight path correlation")
        
        if 'wifi' in signal_counts and signal_counts['wifi'] > total_segments * 0.5:
            print("• High WiFi activity - may interfere with drone detection")
            print("• Consider frequency filtering to isolate drone signals")
        
        if 'bluetooth' in signal_counts:
            print("• Bluetooth detected - verify it's not drone telemetry")
        
        if 'unknown' in signal_counts and signal_counts['unknown'] > total_segments * 0.2:
            print("• Significant unknown signals detected - may need custom classification")
        
        print("\n" + "="*60)
