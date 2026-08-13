"""Extra inspection for SEED-VIG details"""
import os
import numpy as np
import scipy.io as sio

BASE = "e:/final-major-project/data/raw"

# Check SEED-VIG channel names
seed_file = os.path.join(BASE, "SEED-VIG_Official/Raw_Data/1_20151124_noon_2.mat")
mat = sio.loadmat(seed_file)
eeg = mat['EEG']
chn = eeg['chn'][0, 0]  # (1, 17) object array of channel names
sample_rate = eeg['sample_rate'][0, 0][0, 0]
data = eeg['data'][0, 0]

print("SEED-VIG Channel names:")
channel_names = []
for i in range(chn.shape[1]):
    name = str(chn[0, i][0]) if isinstance(chn[0, i], np.ndarray) else str(chn[0, i])
    channel_names.append(name)
    print(f"  Index {i}: {name}")

print(f"\nSample rate: {sample_rate} Hz")
print(f"Data shape: {data.shape}  (note: time x channels)")
print(f"Data min: {data.min():.4f}, max: {data.max():.4f}")
print(f"Duration: {data.shape[0] / sample_rate:.1f} seconds")

# Check perclos alignment
label_file = os.path.join(BASE, "SEED-VIG_Official/perclos_labels/1_20151124_noon_2.mat")
lmat = sio.loadmat(label_file)
perclos = lmat['perclos'].flatten()
print(f"\nPERCLOS: {perclos.shape[0]} labels")
print(f"  Min: {perclos.min():.4f}, Max: {perclos.max():.4f}")
print(f"  Mean: {perclos.mean():.4f}, Std: {perclos.std():.4f}")

# Each experiment has 885 samples => 885 epochs
# 885 epochs * ? seconds/epoch = total duration
total_samples = data.shape[0]
total_duration = total_samples / sample_rate
epoch_duration = total_duration / perclos.shape[0]
print(f"  Total data samples: {total_samples}")
print(f"  Total duration: {total_duration:.1f}s = {total_duration/60:.1f}min")
print(f"  Number of PERCLOS labels: {perclos.shape[0]}")
print(f"  Implied epoch duration: {epoch_duration:.2f}s")
print(f"  Samples per epoch: {int(epoch_duration * sample_rate)}")

# Distribution analysis
alert = np.sum(perclos <= 0.35)
fatigued = np.sum(perclos >= 0.70)
middle = perclos.shape[0] - alert - fatigued
print(f"\n  Alert (<=0.35): {alert} ({100*alert/perclos.shape[0]:.1f}%)")
print(f"  Fatigued (>=0.70): {fatigued} ({100*fatigued/perclos.shape[0]:.1f}%)")
print(f"  Middle (discarded): {middle} ({100*middle/perclos.shape[0]:.1f}%)")

# Count across ALL sessions
print("\nCounting PERCLOS distribution across ALL 23 sessions...")
labels_dir = os.path.join(BASE, "SEED-VIG_Official/perclos_labels")
total_alert = 0
total_fatigued = 0
total_epochs = 0
for lf in sorted(os.listdir(labels_dir)):
    if lf.endswith('.mat'):
        lmat2 = sio.loadmat(os.path.join(labels_dir, lf))
        p = lmat2['perclos'].flatten()
        total_alert += np.sum(p <= 0.35)
        total_fatigued += np.sum(p >= 0.70)
        total_epochs += p.shape[0]
        
print(f"  Total epochs: {total_epochs}")
print(f"  Alert (<=0.35): {total_alert} ({100*total_alert/total_epochs:.1f}%)")
print(f"  Fatigued (>=0.70): {total_fatigued} ({100*total_fatigued/total_epochs:.1f}%)")
print(f"  Middle (discarded): {total_epochs - total_alert - total_fatigued}")

# Check Forehead EEG features (for reference)
print("\n--- Forehead_EEG subdirectories ---")
forehead_dir = os.path.join(BASE, "SEED-VIG_Official/Forehead_EEG")
for item in os.listdir(forehead_dir):
    full = os.path.join(forehead_dir, item)
    if os.path.isdir(full):
        subfiles = os.listdir(full)
        print(f"  {item}/: {len(subfiles)} files")
        if subfiles:
            sf = os.path.join(full, subfiles[0])
            try:
                smat = sio.loadmat(sf)
                for k in smat.keys():
                    if not k.startswith('__'):
                        print(f"    '{k}': shape={smat[k].shape}")
            except:
                print(f"    (could not load)")
