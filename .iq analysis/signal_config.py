"""
Signal Configuration - Frequency bands and characteristics for different signal types
"""

# Frequency bands (in Hz)
SIGNAL_BANDS = {
    'wifi_2_4ghz': {
        'frequency_range': (2400e6, 2485e6),
        'channels': {
            1: 2412e6, 2: 2417e6, 3: 2422e6, 4: 2427e6, 5: 2432e6, 6: 2437e6,
            7: 2442e6, 8: 2447e6, 9: 2452e6, 10: 2457e6, 11: 2462e6, 12: 2467e6, 13: 2472e6
        },
        'channel_width': 20e6,
        'typical_power': -30,  # dBm
        'modulation': 'OFDM'
    },
    'wifi_5ghz': {
        'frequency_range': (5150e6, 5875e6),
        'channels': {
            36: 5180e6, 40: 5200e6, 44: 5220e6, 48: 5240e6,  # Lower band
            149: 5745e6, 153: 5765e6, 157: 5785e6, 161: 5805e6  # Upper band
        },
        'channel_width': 80e6,  # Can be 20, 40, 80, 160 MHz
        'typical_power': -20,  # dBm
        'modulation': 'OFDM'
    },
    'bluetooth': {
        'frequency_range': (2400e6, 2485e6),
        'channels': list(range(79)),  # 79 channels, 1 MHz apart
        'channel_width': 1e6,
        'typical_power': -40,  # dBm
        'modulation': 'FHSS'
    },
    'drone_control_2_4ghz': {
        'frequency_range': (2400e6, 2485e6),
        'common_frequencies': [2405e6, 2410e6, 2415e6, 2420e6, 2425e6, 2430e6, 2435e6, 2440e6, 2445e6, 2450e6, 2455e6, 2460e6, 2465e6, 2470e6, 2475e6, 2480e6],
        'channel_width': 1e6,
        'typical_power': -10,  # dBm (higher power for control)
        'modulation': 'Various'
    },
    'drone_control_5_8ghz': {
        'frequency_range': (5725e6, 5875e6),
        'common_frequencies': [5740e6, 5760e6, 5780e6, 5800e6, 5820e6, 5840e6, 5860e6],
        'channel_width': 20e6,
        'typical_power': 0,  # dBm (higher power for FPV video)
        'modulation': 'Various'
    },
    'ism_900mhz': {
        'frequency_range': (902e6, 928e6),
        'common_frequencies': [915e6],  # US ISM band
        'channel_width': 500e3,
        'typical_power': -20,  # dBm
        'modulation': 'Various'
    }
}

# Signal characteristics for classification
SIGNAL_CHARACTERISTICS = {
    'wifi': {
        'bandwidth_typical': 20e6,  # 20 MHz typical
        'power_pattern': 'continuous',
        'frequency_hopping': False,
        'burst_duration': 'continuous',
        'spectral_shape': 'rectangular'
    },
    'bluetooth': {
        'bandwidth_typical': 1e6,  # 1 MHz per hop
        'power_pattern': 'bursty',
        'frequency_hopping': True,
        'hop_rate': 1600,  # hops per second
        'burst_duration': 0.625e-3,  # 625 microseconds
        'spectral_shape': 'gaussian'
    },
    'drone_control': {
        'bandwidth_typical': 1e6,  # Varies
        'power_pattern': 'periodic',
        'frequency_hopping': False,
        'burst_duration': 'variable',
        'spectral_shape': 'variable'
    },
    'drone_video': {
        'bandwidth_typical': 20e6,  # High bandwidth for video
        'power_pattern': 'continuous',
        'frequency_hopping': False,
        'burst_duration': 'continuous',
        'spectral_shape': 'wide'
    }
}

# Detection thresholds
DETECTION_THRESHOLDS = {
    'noise_floor_db': -80,
    'signal_threshold_db': -60,
    'strong_signal_threshold_db': -40,
    'peak_detection_distance': 50,  # Minimum distance between peaks in FFT bins
    'min_signal_bandwidth_hz': 100e3,  # Minimum bandwidth to consider as signal
    'max_noise_bandwidth_hz': 1e6  # Maximum bandwidth to consider as noise
}

# Analysis parameters
ANALYSIS_PARAMS = {
    'default_sample_rate': 20e6,  # 20 MHz
    'spectrogram_nperseg': 2048,
    'spectrogram_overlap': 0.75,
    'fft_size': 4096,
    'window_type': 'hann'
}
