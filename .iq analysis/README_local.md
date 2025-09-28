# UAV, WiFi, and Bluetooth Detection Project

## 🎯 Project Overview
This project analyzes IQ (In-phase/Quadrature) signal files to detect and classify UAV, WiFi, and Bluetooth signals using advanced signal processing and machine learning techniques.

## 📁 Project Structure
```
d:\major project k\
├── drone_signal 01.iq              # IQ signal file 1 (171.9 MB, 1.13 seconds)
├── drone_signal 02.iq              # IQ signal file 2 (526.5 MB, 3.45 seconds)
├── iq_signal_analyzer.py           # Core signal analysis class
├── signal_classifier.py            # ML-based signal classification
├── signal_config.py               # Signal configuration and frequency bands
├── optimized_uav_detection.py      # Main analysis script (memory-optimized)
├── iq_file_summary.py             # Detailed file analysis and visualization
├── requirements.txt               # Python dependencies
├── drone_signal 01_time_domain.png # Time domain visualization
├── drone_signal 01_spectrum.png   # Frequency spectrum visualization
├── README.md                      # Project documentation
└── .venv/                         # Virtual environment
```

## 🚀 Setup Complete
✅ **Virtual Environment**: Created and activated Python 3.10.0 virtual environment  
✅ **Dependencies**: Installed all required packages (numpy, scipy, matplotlib, pandas, seaborn, scikit-learn)  
✅ **Analysis Tools**: Ready to analyze IQ signal files  
✅ **Visualizations**: Generated time domain and spectrum plots  

## 📊 Analysis Results Summary

### File 1: drone_signal 01.iq
- **Size**: 171.9 MB, 22.5M samples
- **Duration**: 1.13 seconds @ 20MHz sampling
- **Signal Power**: Mean -78.75 dB, Peak -66.23 dB
- **Dynamic Range**: 12.53 dB
- **Activity**: 0.5% above threshold
- **Dominant Frequency**: -5.38 MHz

### File 2: drone_signal 02.iq
- **Size**: 526.5 MB, 69M samples  
- **Duration**: 3.45 seconds @ 20MHz sampling
- **Signal Power**: Mean -78.90 dB, Peak -57.29 dB
- **Dynamic Range**: 21.61 dB (higher than file 1)
- **Activity**: 0.6% above threshold
- **Dominant Frequency**: 8.25 MHz

## 🔧 Available Scripts

### 1. Optimized Analysis
```bash
python optimized_uav_detection.py
```
Memory-efficient analysis with downsampling for large files.

### 2. Detailed Summary
```bash
python iq_file_summary.py
```
Comprehensive statistics and visualization generation.



## 🎯 Next Steps & Recommendations

### Immediate Actions:
1. **Review Generated Visualizations**: Check the PNG files for signal patterns
2. **Adjust Parameters**: Modify sample rates and analysis parameters based on your setup
3. **Signal Classification**: Train the classifier with known signal types

### Advanced Development:
1. **Real-time Processing**: Implement streaming analysis for live signals
2. **Database Integration**: Store analysis results for pattern recognition
3. **Web Interface**: Create a dashboard for monitoring and visualization
4. **Machine Learning Enhancement**: Train models on your specific signal types

### Signal Processing Enhancements:
1. **Frequency Band Detection**: Implement automatic WiFi/Bluetooth band detection
2. **Protocol Analysis**: Add specific protocol decoders
3. **Anomaly Detection**: Identify unusual or suspicious signals
4. **Geolocation**: Implement direction finding for signal sources

## 🔍 Signal Characteristics Observed

Both files show:
- Low signal activity (< 1% above threshold) - mostly noise
- Negative dominant frequencies suggest potential DC offset or processing artifacts
- File 2 has higher dynamic range, indicating more signal variation
- Both files appear to contain primarily noise with some embedded signals

## 💡 Technical Notes

### Memory Optimization:
- Large files require downsampling for analysis
- Use subset analysis for initial classification
- Implement streaming processing for real-time applications

### Signal Processing:
- 20MHz sampling rate assumed (adjust based on your hardware)
- Complex64 format detected (I/Q interleaved)
- Frequency analysis reveals potential signal content

## 🛠️ Environment Details
- **Python**: 3.10.0
- **Virtual Environment**: Located in `.venv/`
- **Key Packages**: numpy 2.2.6, scipy 1.15.3, matplotlib 3.10.6, scikit-learn 1.7.2

## 📞 Usage Examples

```python
# Quick analysis
from iq_signal_analyzer import IQSignalAnalyzer
analyzer = IQSignalAnalyzer(sample_rate=20e6)
analyzer.load_iq_file('drone_signal 01.iq')
analyzer.plot_time_domain(num_samples=50000)

# Classification
from signal_classifier import SignalClassifier
classifier = SignalClassifier(sample_rate=20e6)
features = classifier.extract_features(data_subset)
results = classifier.classify_signals()
```

Your UAV detection system is now ready for analysis and further development! 🚁📡