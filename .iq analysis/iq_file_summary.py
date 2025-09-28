"""
IQ File Data Summary and Statistics
Provides detailed analysis of the IQ files without heavy visualizations
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def analyze_iq_file_details():
    """Detailed analysis of IQ files"""
    print("📊 Detailed IQ File Analysis")
    print("="*50)
    
    iq_files = list(Path('.').glob('*.iq'))
    
    for iq_file in iq_files:
        print(f"\n🔍 File: {iq_file.name}")
        print("-" * 30)
        
        # Try different data types
        for dtype in [np.complex64, np.complex128, np.int16]:
            try:
                data = np.fromfile(iq_file, dtype=dtype)
                
                print(f"📈 Data Type: {dtype}")
                print(f"📏 File Size: {iq_file.stat().st_size / (1024*1024):.1f} MB")
                print(f"🔢 Total Samples: {len(data):,}")
                
                if dtype in [np.complex64, np.complex128]:
                    sample_rate = 20e6  # Assume 20 MHz
                    duration = len(data) / sample_rate
                    print(f"⏱️  Duration (@ 20MHz): {duration:.2f} seconds")
                    
                    # Signal statistics
                    i_component = data.real
                    q_component = data.imag
                    magnitude = np.abs(data)
                    
                    print(f"\n📊 Signal Statistics:")
                    print(f"   I Component - Mean: {np.mean(i_component):.2e}, Std: {np.std(i_component):.2e}")
                    print(f"   Q Component - Mean: {np.mean(q_component):.2e}, Std: {np.std(q_component):.2e}")
                    print(f"   Magnitude   - Mean: {np.mean(magnitude):.2e}, Max: {np.max(magnitude):.2e}")
                    
                    # Power analysis
                    power = magnitude**2
                    mean_power_db = 10 * np.log10(np.mean(power) + 1e-12)
                    max_power_db = 10 * np.log10(np.max(power) + 1e-12)
                    
                    print(f"   Mean Power: {mean_power_db:.2f} dB")
                    print(f"   Peak Power: {max_power_db:.2f} dB")
                    print(f"   Dynamic Range: {max_power_db - mean_power_db:.2f} dB")
                    
                    # Basic frequency analysis (on subset to save memory)
                    subset_size = min(100000, len(data))
                    subset = data[:subset_size]
                    
                    fft_data = np.fft.fft(subset)
                    freqs = np.fft.fftfreq(len(subset), 1/sample_rate)
                    power_spectrum = np.abs(fft_data)**2
                    
                    # Find dominant frequency
                    max_power_idx = np.argmax(power_spectrum)
                    dominant_freq = freqs[max_power_idx]
                    
                    print(f"   Dominant Freq: {dominant_freq/1e6:.2f} MHz")
                    
                    # Signal activity analysis
                    threshold = np.mean(magnitude) + 3 * np.std(magnitude)
                    active_samples = np.sum(magnitude > threshold)
                    activity_percentage = (active_samples / len(data)) * 100
                    
                    print(f"   Signal Activity: {activity_percentage:.1f}% above threshold")
                    
                break
                
            except Exception as e:
                continue
        else:
            print(f"❌ Could not read {iq_file.name} with any supported format")

def create_simple_visualization():
    """Create simple non-GUI visualizations saved as images"""
    print(f"\n🎨 Creating visualizations...")
    
    # Set non-interactive backend
    plt.switch_backend('Agg')
    
    iq_files = list(Path('.').glob('*.iq'))
    
    for iq_file in iq_files[:1]:  # Analyze first file only to save time
        try:
            data = np.fromfile(iq_file, dtype=np.complex64)
            
            # Downsample for visualization
            downsample_factor = max(1, len(data) // 10000)  # Target ~10k points
            data_vis = data[::downsample_factor]
            
            # Create time domain plot
            fig, axes = plt.subplots(3, 1, figsize=(12, 8))
            
            time_axis = np.arange(len(data_vis)) * downsample_factor / 20e6  # 20MHz sample rate
            
            axes[0].plot(time_axis[:5000], data_vis.real[:5000])
            axes[0].set_title(f'I Component - {iq_file.name}')
            axes[0].set_ylabel('Amplitude')
            axes[0].grid(True)
            
            axes[1].plot(time_axis[:5000], data_vis.imag[:5000])
            axes[1].set_title('Q Component')
            axes[1].set_ylabel('Amplitude')
            axes[1].grid(True)
            
            axes[2].plot(time_axis[:5000], np.abs(data_vis[:5000]))
            axes[2].set_title('Magnitude')
            axes[2].set_xlabel('Time (seconds)')
            axes[2].set_ylabel('Amplitude')
            axes[2].grid(True)
            
            plt.tight_layout()
            plt.savefig(f'{iq_file.stem}_time_domain.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            # Create simple spectrum plot
            subset = data_vis[:min(8192, len(data_vis))]
            fft_data = np.fft.fft(subset)
            freqs = np.fft.fftfreq(len(subset), downsample_factor/20e6)
            freqs = np.fft.fftshift(freqs)
            power_spectrum = np.fft.fftshift(np.abs(fft_data)**2)
            
            plt.figure(figsize=(12, 6))
            plt.plot(freqs/1e6, 10*np.log10(power_spectrum + 1e-12))
            plt.title(f'Power Spectrum - {iq_file.name}')
            plt.xlabel('Frequency (MHz)')
            plt.ylabel('Power (dB)')
            plt.grid(True)
            plt.savefig(f'{iq_file.stem}_spectrum.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Saved visualizations for {iq_file.name}")
            
        except Exception as e:
            print(f"❌ Could not create visualization for {iq_file.name}: {e}")

if __name__ == "__main__":
    analyze_iq_file_details()
    create_simple_visualization()
    print(f"\n🎉 Analysis complete! Check generated PNG files for visualizations.")