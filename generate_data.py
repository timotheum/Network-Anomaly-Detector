import pandas as pd
import numpy as np
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

print("Generating synthetic network traffic data...")

def generate_normal(n=5000):
    """Normal ISP traffic patterns"""
    return pd.DataFrame({
        'packets_per_sec':      np.random.normal(150, 50, n).clip(10, 500),
        'bytes_per_sec':        np.random.normal(50000, 15000, n).clip(1000, 200000),
        'unique_dest_ports':    np.random.randint(1, 10, n),
        'unique_src_ips':       np.random.randint(1, 20, n),
        'avg_packet_size':      np.random.normal(800, 200, n).clip(64, 1500),
        'connection_count':     np.random.randint(5, 100, n),
        'protocol_tcp_ratio':   np.random.uniform(0.5, 0.9, n),
        'protocol_udp_ratio':   np.random.uniform(0.05, 0.3, n),
        'protocol_icmp_ratio':  np.random.uniform(0.01, 0.1, n),
        'login_attempts':       np.random.randint(0, 3, n),
        'failed_logins':        np.random.randint(0, 2, n),
        'target_port_22':       np.random.randint(0, 2, n),
        'target_port_23':       np.random.randint(0, 1, n),
        'target_port_8728':     np.random.randint(0, 1, n),
        'duration_seconds':     np.random.normal(300, 100, n).clip(10, 3600),
        'label': 0  # normal
    })

def generate_ddos(n=1500):
    """DDoS attack patterns - packet rate spikes, high volume"""
    return pd.DataFrame({
        'packets_per_sec':      np.random.normal(8000, 2000, n).clip(2000, 50000),
        'bytes_per_sec':        np.random.normal(500000, 100000, n).clip(100000, 2000000),
        'unique_dest_ports':    np.random.randint(1, 5, n),
        'unique_src_ips':       np.random.randint(100, 5000, n),
        'avg_packet_size':      np.random.normal(200, 100, n).clip(40, 600),
        'connection_count':     np.random.randint(500, 5000, n),
        'protocol_tcp_ratio':   np.random.uniform(0.0, 0.3, n),
        'protocol_udp_ratio':   np.random.uniform(0.5, 0.95, n),
        'protocol_icmp_ratio':  np.random.uniform(0.1, 0.5, n),
        'login_attempts':       np.random.randint(0, 5, n),
        'failed_logins':        np.random.randint(0, 3, n),
        'target_port_22':       np.random.randint(0, 2, n),
        'target_port_23':       np.random.randint(0, 1, n),
        'target_port_8728':     np.random.randint(0, 1, n),
        'duration_seconds':     np.random.normal(60, 30, n).clip(5, 300),
        'label': 1  # ddos
    })

def generate_portscan(n=1500):
    """Port scan patterns - many unique dest ports, fast low-byte connections"""
    return pd.DataFrame({
        'packets_per_sec':      np.random.normal(500, 100, n).clip(100, 2000),
        'bytes_per_sec':        np.random.normal(8000, 2000, n).clip(1000, 30000),
        'unique_dest_ports':    np.random.randint(100, 65535, n),
        'unique_src_ips':       np.random.randint(1, 5, n),
        'avg_packet_size':      np.random.normal(60, 10, n).clip(40, 100),
        'connection_count':     np.random.randint(200, 2000, n),
        'protocol_tcp_ratio':   np.random.uniform(0.7, 1.0, n),
        'protocol_udp_ratio':   np.random.uniform(0.0, 0.2, n),
        'protocol_icmp_ratio':  np.random.uniform(0.0, 0.05, n),
        'login_attempts':       np.random.randint(0, 3, n),
        'failed_logins':        np.random.randint(0, 2, n),
        'target_port_22':       np.random.randint(0, 3, n),
        'target_port_23':       np.random.randint(0, 2, n),
        'target_port_8728':     np.random.randint(0, 2, n),
        'duration_seconds':     np.random.normal(120, 60, n).clip(10, 600),
        'label': 2  # portscan
    })

def generate_bruteforce(n=1500):
    """Brute force patterns - mass login attempts to Mikrotik ports"""
    return pd.DataFrame({
        'packets_per_sec':      np.random.normal(300, 100, n).clip(50, 1000),
        'bytes_per_sec':        np.random.normal(15000, 5000, n).clip(2000, 50000),
        'unique_dest_ports':    np.random.randint(1, 4, n),
        'unique_src_ips':       np.random.randint(1, 50, n),
        'avg_packet_size':      np.random.normal(200, 50, n).clip(64, 500),
        'connection_count':     np.random.randint(100, 1000, n),
        'protocol_tcp_ratio':   np.random.uniform(0.8, 1.0, n),
        'protocol_udp_ratio':   np.random.uniform(0.0, 0.1, n),
        'protocol_icmp_ratio':  np.random.uniform(0.0, 0.02, n),
        'login_attempts':       np.random.randint(50, 500, n),
        'failed_logins':        np.random.randint(45, 495, n),
        'target_port_22':       np.random.randint(5, 50, n),
        'target_port_23':       np.random.randint(2, 30, n),
        'target_port_8728':     np.random.randint(10, 100, n),
        'duration_seconds':     np.random.normal(180, 60, n).clip(30, 900),
        'label': 3  # bruteforce
    })

# Generate all classes
normal     = generate_normal(5000)
ddos       = generate_ddos(1500)
portscan   = generate_portscan(1500)
bruteforce = generate_bruteforce(1500)

# Combine and shuffle
df = pd.concat([normal, ddos, portscan, bruteforce], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
df.to_csv("network_data.csv", index=False)

print(f"Dataset generated: {len(df)} total samples")
print(f"Class distribution:")
print(df['label'].value_counts().sort_index().rename({
    0: 'Normal',
    1: 'DDoS',
    2: 'Port Scan',
    3: 'Brute Force'
}))
print(f"\nSaved to network_data.csv")
print(f"Features: {len(df.columns)-1}")