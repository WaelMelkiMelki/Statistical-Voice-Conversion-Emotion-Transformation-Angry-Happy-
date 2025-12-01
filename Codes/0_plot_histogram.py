import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# --- CONFIGURATION ---
BASE_DIR = 'cache_feats/'  # Dossier win tkhabbaw l .npz
EMOTIONS = ['Angry', 'Happy']
COLORS = ['red', 'green']

def get_logf0_data(emotion):
    """Yjib l'Log-F0 mta3 emotion mou3ayna"""
    files = glob.glob(os.path.join(BASE_DIR, f"{emotion}_*.npz"))
    all_f0 = []
    
    print(f"Chargement {emotion} ({len(files)} fichiers)...")
    for f in files:
        try:
            data = np.load(f)
            # Nekhdhou kan l'voisé (win vuv == 1)
            f0 = data['logf0']
            vuv = data['vuv']
            voiced_f0 = f0[vuv == 1]
            all_f0.append(voiced_f0)
        except:
            continue
            
    if all_f0:
        return np.concatenate(all_f0)
    return np.array([])

# --- MAIN ---
if __name__ == "__main__":
    plt.figure(figsize=(10, 6))
    
    for emotion, color in zip(EMOTIONS, COLORS):
        data = get_logf0_data(emotion)
        if len(data) > 0:
            # Rasm l'Histogramme
            plt.hist(data, bins=50, density=True, alpha=0.6, color=color, label=emotion)
            
            # Rasm l'Courbe (Distribution Normale)
            mu, std = np.mean(data), np.std(data)
            x = np.linspace(min(data), max(data), 100)
            p = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / std) ** 2)
            plt.plot(x, p, color=color, linewidth=2)
            print(f"{emotion}: Mu={mu:.2f}, Std={std:.2f}")

    plt.title("Distribution Log-F0 : Angry vs Happy")
    plt.xlabel("Log-F0")
    plt.ylabel("Densité")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Sauvegarde
    output_file = "histogramme_f0_Angry_vs_Happy.png"
    plt.savefig(output_file)
    print(f"\n✅ Taswira 7adhra! Mawjouda fi: {os.path.abspath(output_file)}")
    plt.show()