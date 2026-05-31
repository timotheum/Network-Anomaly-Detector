import joblib
import numpy as np
import pandas as pd

# Load trained model and scaler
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

def classify_traffic(sample: dict):
    """Classify a single network traffic sample"""
    df = pd.DataFrame([sample])
    scaled = scaler.transform(df[feature_names])
    prediction = model.predict(scaled)[0]
    probabilities = model.predict_proba(scaled)[0]
    confidence = probabilities[prediction] * 100
    return prediction, confidence, probabilities

def print_result(sample, prediction, confidence, probabilities):
    print("\n" + "="*50)
    print("NETWORK TRAFFIC ANALYSIS")
    print("="*50)
    print(f"Result:     {label_names[prediction]}")
    print(f"Confidence: {confidence:.1f}%")
    print("\nClass probabilities:")
    for i, (name, prob) in enumerate(zip(label_names.values(), probabilities)):
        bar = '█' * int(prob * 30)
        print(f"  {name:<20} {prob*100:5.1f}% {bar}")
    print("="*50)

print("Network Anomaly Detector — Ready")
print("Testing with known traffic patterns...\n")

# ── Test 1: Normal traffic ────────────────────────────────────────────────────
normal_sample = {
    'packets_per_sec': 145, 'bytes_per_sec': 48000,
    'unique_dest_ports': 4, 'unique_src_ips': 8,
    'avg_packet_size': 820, 'connection_count': 45,
    'protocol_tcp_ratio': 0.72, 'protocol_udp_ratio': 0.20,
    'protocol_icmp_ratio': 0.04, 'login_attempts': 1,
    'failed_logins': 0, 'target_port_22': 1,
    'target_port_23': 0, 'target_port_8728': 0,
    'duration_seconds': 290
}
pred, conf, probs = classify_traffic(normal_sample)
print("Test 1 — Normal traffic:")
print_result(normal_sample, pred, conf, probs)

# ── Test 2: DDoS attack ───────────────────────────────────────────────────────
ddos_sample = {
    'packets_per_sec': 9500, 'bytes_per_sec': 520000,
    'unique_dest_ports': 2, 'unique_src_ips': 2500,
    'avg_packet_size': 180, 'connection_count': 3200,
    'protocol_tcp_ratio': 0.05, 'protocol_udp_ratio': 0.88,
    'protocol_icmp_ratio': 0.35, 'login_attempts': 2,
    'failed_logins': 1, 'target_port_22': 0,
    'target_port_23': 0, 'target_port_8728': 0,
    'duration_seconds': 45
}
pred, conf, probs = classify_traffic(ddos_sample)
print("Test 2 — DDoS attack:")
print_result(ddos_sample, pred, conf, probs)

# ── Test 3: Port scan ─────────────────────────────────────────────────────────
portscan_sample = {
    'packets_per_sec': 480, 'bytes_per_sec': 7500,
    'unique_dest_ports': 4500, 'unique_src_ips': 2,
    'avg_packet_size': 62, 'connection_count': 850,
    'protocol_tcp_ratio': 0.95, 'protocol_udp_ratio': 0.04,
    'protocol_icmp_ratio': 0.01, 'login_attempts': 1,
    'failed_logins': 0, 'target_port_22': 2,
    'target_port_23': 1, 'target_port_8728': 1,
    'duration_seconds': 110
}
pred, conf, probs = classify_traffic(portscan_sample)
print("Test 3 — Port scan:")
print_result(portscan_sample, pred, conf, probs)

# ── Test 4: Brute force ───────────────────────────────────────────────────────
bruteforce_sample = {
    'packets_per_sec': 280, 'bytes_per_sec': 14000,
    'unique_dest_ports': 3, 'unique_src_ips': 12,
    'avg_packet_size': 195, 'connection_count': 420,
    'protocol_tcp_ratio': 0.97, 'protocol_udp_ratio': 0.02,
    'protocol_icmp_ratio': 0.01, 'login_attempts': 280,
    'failed_logins': 275, 'target_port_22': 35,
    'target_port_23': 18, 'target_port_8728': 65,
    'duration_seconds': 195
}
pred, conf, probs = classify_traffic(bruteforce_sample)
print("Test 4 — Brute force attack:")
print_result(bruteforce_sample, pred, conf, probs)