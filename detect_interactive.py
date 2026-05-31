import joblib
import numpy as np
import pandas as pd

model = joblib.load('rf_model.pkl')
scaler = joblib.load('scaler.pkl')

label_names = {
    0: '✅ NORMAL',
    1: '🚨 DDoS ATTACK',
    2: '🔍 PORT SCAN',
    3: '🔐 BRUTE FORCE'
}

feature_names = [
    'packets_per_sec', 'bytes_per_sec', 'unique_dest_ports',
    'unique_src_ips', 'avg_packet_size', 'connection_count',
    'protocol_tcp_ratio', 'protocol_udp_ratio', 'protocol_icmp_ratio',
    'login_attempts', 'failed_logins', 'target_port_22',
    'target_port_23', 'target_port_8728', 'duration_seconds'
]

def classify_traffic(sample):
    df = pd.DataFrame([sample])
    scaled = scaler.transform(df[feature_names])
    prediction = model.predict(scaled)[0]
    probabilities = model.predict_proba(scaled)[0]
    confidence = probabilities[prediction] * 100
    return prediction, confidence, probabilities

def get_float(prompt, default):
    try:
        val = input(f"{prompt} [{default}]: ").strip()
        return float(val) if val else default
    except ValueError:
        return default

def get_int(prompt, default):
    try:
        val = input(f"{prompt} [{default}]: ").strip()
        return int(val) if val else default
    except ValueError:
        return default

print("\n" + "="*50)
print("NETWORK ANOMALY DETECTOR")
print("Enter traffic metrics (press Enter to use default)")
print("="*50)

while True:
    print("\nEnter traffic sample:")
    sample = {
        'packets_per_sec':     get_float("Packets per second", 150),
        'bytes_per_sec':       get_float("Bytes per second", 50000),
        'unique_dest_ports':   get_int("Unique destination ports", 5),
        'unique_src_ips':      get_int("Unique source IPs", 10),
        'avg_packet_size':     get_float("Average packet size (bytes)", 800),
        'connection_count':    get_int("Connection count", 50),
        'protocol_tcp_ratio':  get_float("TCP ratio (0-1)", 0.7),
        'protocol_udp_ratio':  get_float("UDP ratio (0-1)", 0.2),
        'protocol_icmp_ratio': get_float("ICMP ratio (0-1)", 0.05),
        'login_attempts':      get_int("Login attempts", 1),
        'failed_logins':       get_int("Failed logins", 0),
        'target_port_22':      get_int("Connections to port 22 (SSH)", 1),
        'target_port_23':      get_int("Connections to port 23 (Telnet)", 0),
        'target_port_8728':    get_int("Connections to port 8728 (Mikrotik)", 0),
        'duration_seconds':    get_float("Duration (seconds)", 300),
    }

    prediction, confidence, probabilities = classify_traffic(sample)

    print("\n" + "="*50)
    print("ANALYSIS RESULT")
    print("="*50)
    print(f"Classification: {label_names[prediction]}")
    print(f"Confidence:     {confidence:.1f}%")
    print("\nAll probabilities:")
    for i, (name, prob) in enumerate(zip(label_names.values(), probabilities)):
        bar = '█' * int(prob * 30)
        print(f"  {name:<20} {prob*100:5.1f}% {bar}")
    print("="*50)

    again = input("\nAnalyze another sample? (y/n): ").strip().lower()
    if again != 'y':
        print("Detector shutting down. Stay safe out there Tim!")
        break