"""
Optimized UAV Detection Demo - Memory-efficient analysis
This script analyzes .iq files with reduced memory usage
"""

from iq_signal_analyzer import IQSignalAnalyzer
from signal_classifier import SignalClassifier
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def analyze_iq_files_optimized():
    """Memory-optimized analysis function"""
    print("🛸 UAV Detection System - Optimized Signal Analysis")
    print("="*60)
    
    # Find IQ files
    iq_files = list(Path('.').glob('*.iq'))
    
    if not iq_files:
        print("❌ No .iq files found in current directory")
        return
    
    print(f"📁 Found {len(iq_files)} IQ file(s):")
    for i, file in enumerate(iq_files, 1):
        print(f"   {i}. {file.name}")
    
    # Analyze each file with memory optimization
    for iq_file in iq_files:
        print(f"\n🔍 Analyzing: {iq_file.name}")
        print("-" * 40)
        
        # Initialize analyzer
        analyzer = IQSignalAnalyzer(sample_rate=20e6)
        
        # Load file
        loaded = False
        for dtype in [np.complex64, np.complex128, np.int16]:
            try:
                if analyzer.load_iq_file(iq_file, dtype=dtype):
                    loaded = True
                    break
            except:
                continue
        
        if not loaded:
            print(f"❌ Could not load {iq_file.name}")
            continue
        
        # Step 1: Basic file info
        print(f"📊 File Information:")
        print(f"   - Samples: {len(analyzer.data):,}")
        print(f"   - Duration: {len(analyzer.data) / analyzer.sample_rate:.2f} seconds")
        print(f"   - Data type: {analyzer.data.dtype}")
        
        # Step 2: Time domain analysis (limited samples)
        print("📈 Step 2: Time Domain Analysis (First 50k samples)")
        analyzer.plot_time_domain(num_samples=50000)
        
        # Step 3: Signal characteristics analysis
        print("🔍 Step 3: Signal Characteristics Analysis")
        # Use only first 2 seconds to avoid memory issues
        analysis_duration = min(2.0, len(analyzer.data) / analyzer.sample_rate)
        characteristics = analyzer.analyze_signal_characteristics(duration_seconds=analysis_duration)
        
        # Step 4: Frequency analysis with downsampling
        print("🎵 Step 4: Frequency Analysis (Downsampled)")
        # Use every 10th sample to reduce memory usage
        downsample_factor = 10
        downsampled_data = analyzer.data[::downsample_factor]
        effective_sample_rate = analyzer.sample_rate / downsample_factor
        
        # Create spectrogram with reduced resolution
        temp_analyzer = IQSignalAnalyzer(sample_rate=effective_sample_rate)
        temp_analyzer.data = downsampled_data
        temp_analyzer.filename = f"{analyzer.filename} (downsampled)"
        
        frequencies, times, spectrogram_db = temp_analyzer.create_spectrogram(
            nperseg=512,  # Reduced from 2048
            duration_seconds=min(1.0, len(downsampled_data) / effective_sample_rate)
        )
        
        # Step 5: Signal classification
        print("🤖 Step 5: Signal Classification")
        classifier = SignalClassifier(sample_rate=analyzer.sample_rate)
        
        # Use smaller subset for classification
        subset_size = min(500000, len(analyzer.data))  # 500k samples max
        data_subset = analyzer.data[:subset_size]
        
        features = classifier.extract_features(data_subset, segment_duration=0.05)
        classifications = classifier.classify_signals()
        
        # Generate simplified report
        print("\n📋 Analysis Summary:")
        if hasattr(classifier, 'signal_types') and classifier.signal_types:
            for signal_type, confidence in classifier.signal_types.items():
                print(f"   - {signal_type}: {confidence:.1f}%")
        
        print(f"✅ Analysis complete for {iq_file.name}\n")
        
        # Clear memory
        del temp_analyzer
        del downsampled_data
        
    print("🎉 All files analyzed successfully!")

if __name__ == "__main__":
    # Set matplotlib backend to avoid GUI issues
    plt.switch_backend('Agg')  # Use non-interactive backend
    
    try:
        analyze_iq_files_optimized()
    except KeyboardInterrupt:
        print("\n⚠️  Analysis interrupted by user")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        print("💡 Try running with smaller file sizes or more memory")