import numpy as np
import os
import librosa
import scipy.io.wavfile as wavfile
import pyworld as pw

# ====================================================================
## ⚙ CONFIGURATION STATISTIQUE (A REMPLIR AVEC TES RESULTATS)
# ====================================================================

# Copie ici les valeurs obtenues avec 0_calculate_f0_stat.py
# Source: Angry
MU_SRC  = 5.4164   # MU_LOGF0_SOURCE
STD_SRC = 0.3651   # STD_LOGF0_SOURCE

# Cible: Happy
MU_TGT  = 5.4657   # MU_LOGF0_TARGET
STD_TGT = 0.4079   # STD_LOGF0_TARGET

# ====================================================================
## ⚙ CONFIGURATION FICHIERS
# ====================================================================

# Fichier à convertir (Angry)
# Utilise le chemin correct avec r""
TEST_WAV_PATH = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion\Angry\03a01Wa.wav"

OUTPUT_DIR = 'resultats_conversion_f0_simple'
OUTPUT_NAME = 'conversion_f0_lineaire.wav'

# Paramètres WORLD
SR = 16000
FRAME_PERIOD = 5.0

# ====================================================================
## 🧮 FONCTION DE CONVERSION LINÉAIRE
# ====================================================================

def convert_f0_linear(f0, mu_src, std_src, mu_tgt, std_tgt):
    """
    Applique la transformation : y = (x - mu_x) / std_x * std_y + mu_y
    Uniquement sur les parties voisées (F0 > 0).
    """
    f0_converted = np.zeros_like(f0)
    
    # Identifier les parties voisées
    voiced_indices = f0 > 0
    
    if np.sum(voiced_indices) > 0:
        # 1. Extraire F0 voisé
        src_f0_voiced = f0[voiced_indices]
        
        # 2. Passage au Logarithme
        src_log_f0 = np.log(src_f0_voiced)
        
        # 3. Normalisation (Z-Score) : (x - mu) / sigma
        z_score = (src_log_f0 - mu_src) / std_src
        
        # 4. Dénormalisation vers la cible : z * sigma_tgt + mu_tgt
        tgt_log_f0 = (z_score * std_tgt) + mu_tgt
        
        # 5. Retour au domaine linéaire (Exponentielle)
        tgt_f0_voiced = np.exp(tgt_log_f0)
        
        # 6. Remettre dans le vecteur original
        f0_converted[voiced_indices] = tgt_f0_voiced
        
    return f0_converted

# ====================================================================
## ▶️ EXÉCUTION PRINCIPALE
# ====================================================================

if __name__ == '__main__':
    print(f"=== CONVERSION F0 LINÉAIRE : Angry -> Happy ===")
    print(f"Source: {TEST_WAV_PATH}")
    
    if not os.path.exists(TEST_WAV_PATH):
        print("❌ Erreur : Fichier introuvable. Vérifiez le chemin.")
        exit()

    # 1. Chargement et Analyse
    print("\n1. Analyse WORLD (Extraction F0, SP, AP)...")
    y, _ = librosa.load(TEST_WAV_PATH, sr=SR, mono=True)
    y = y.astype(np.float64)
    
    f0, t = pw.harvest(y, SR, frame_period=FRAME_PERIOD)
    sp = pw.cheaptrick(y, f0, t, SR)
    ap = pw.d4c(y, f0, t, SR)
    
    print(f"   F0 Original Moyen (Voisé): {np.mean(f0[f0>0]):.2f} Hz")

    # 2. Conversion de F0
    print("\n2. Application de la transformation linéaire...")
    f0_converted = convert_f0_linear(f0, MU_SRC, STD_SRC, MU_TGT, STD_TGT)
    
    print(f"   F0 Converti Moyen (Voisé): {np.mean(f0_converted[f0_converted>0]):.2f} Hz")

    # 3. Synthèse
    print("\n3. Synthèse avec F0 modifié (SP et AP originaux)...")
    y_converted = pw.synthesize(f0_converted, sp, ap, SR, frame_period=FRAME_PERIOD)
    
    # 4. Sauvegarde
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    
    # Normalisation pour éviter saturation
    y_converted = y_converted / np.max(np.abs(y_converted)) * 0.99
    
    wavfile.write(out_path, SR, (y_converted * 32767).astype(np.int16))
    
    print(f"\n✅ Conversion terminée !")
    print(f"📁 Résultat sauvegardé dans : {out_path}")
    print("🎧 Écoutez le fichier pour voir si l'intonation a changé vers 'Happy'.")