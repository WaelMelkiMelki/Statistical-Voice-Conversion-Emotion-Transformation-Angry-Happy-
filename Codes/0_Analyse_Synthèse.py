import numpy as np
import os
import librosa
import scipy.io.wavfile as wavfile
import pyworld as pw
from scipy.fftpack import dct, idct
import sys

# ====================================================================
## ⚙Configuration Globale et Constantes
# ====================================================================

# Définitions du Vocodeur WORLD - COHÉRENT avec script 1
SR = 16000          # Fréquence d'échantillonnage
FRAME_PERIOD = 5.0  # Période de trame en ms (5 ms - COHÉRENT avec script 1)
FFT_SIZE = 1024     # Taille FFT - CORRIGÉ pour cohérence avec pyworld

# Définitions des Mel-Cepstrum - COHÉRENT avec script 1
MCEP_DIM = 24       # Dimension des MCEP (identique script 1)

# Chemins
#TEST_WAV_PATH = "Dataset\Emotion\Angry\\03a01Wa.wav"
# Zid 7arf 'r' 9bal l'guillemets bech Python ya9ra l'chemin s7i7 fi Windows
TEST_WAV_PATH = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion\Angry\03a01Wa.wav"
OUTPUT_WAV_DIR = 'test_reversibility_output'
OUTPUT_PREFIX = 'reconstruction_test'

# ====================================================================
## Fonctions Utilitaires 
# ====================================================================

def encode_sp_to_mcep(sp, dim=MCEP_DIM):
    """
    Convertit SP en MCEP en utilisant EXACTEMENT la même méthode que script 1.
    """
    eps = 1e-8
    logsp = np.log(np.maximum(sp, eps))
    mcep = dct(logsp, type=2, axis=1, norm='ortho')[:, :dim]
    return mcep

def decode_mcep_to_sp(mcep, fft_size):
    """
    Reconstruit le spectre (SP) à partir du MCEP avec dimensions CORRECTES.
    """
    n_frames = mcep.shape[0]
    sp_dim = int(fft_size / 2) + 1  # 513 pour FFT_SIZE=1024
    
    # Reconstruire avec la bonne dimension
    mcep_full = np.zeros((n_frames, sp_dim))
    mcep_full[:, :min(MCEP_DIM, sp_dim)] = mcep[:, :min(MCEP_DIM, sp_dim)]
    
    # iDCT pour reconstruire le log-spectre
    logsp_reconstructed = idct(mcep_full, type=2, axis=1, norm='ortho')
    
    # Exponentier pour obtenir le SP
    sp_reconstructed = np.exp(logsp_reconstructed)
    
    return sp_reconstructed

def compute_deltas(mcep, width=9):
    """
    Calcule les deltas et double-deltas COHÉRENTS avec script 1.
    """
    if mcep.shape[0] < width:
        return np.zeros_like(mcep), np.zeros_like(mcep)
    
    mcep_T = mcep.T
    mcep_delta_T = librosa.feature.delta(mcep_T, width=width)
    mcep_double_delta_T = librosa.feature.delta(mcep_delta_T, width=width)
    
    return mcep_delta_T.T, mcep_double_delta_T.T

def normalize_audio(signal):
    """
    Normalise le signal audio pour éviter l'écrêtage.
    """
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        normalized_signal = signal * (0.99 / max_val)
    else:
        normalized_signal = signal
    return normalized_signal

def safe_harvest(y, sr, frame_period):
    """Wrapper pour pyworld.harvest avec gestion d'erreurs."""
    try:
        f0, t = pw.harvest(y.astype(np.float64), sr, frame_period=frame_period)
        return f0, t
    except Exception as e:
        raise RuntimeError(f"pyworld.harvest failed: {e}")

def safe_cheaptrick(y, f0, t, sr, fft_size):
    """Wrapper pour pyworld.cheaptrick avec gestion d'erreurs."""
    try:
        sp = pw.cheaptrick(y.astype(np.float64), f0, t, sr, fft_size=fft_size)
        return sp
    except Exception as e:
        raise RuntimeError(f"pyworld.cheaptrick failed: {e}")

def safe_d4c(y, f0, t, sr, fft_size):
    """Wrapper pour pyworld.d4c avec gestion d'erreurs."""
    try:
        ap = pw.d4c(y.astype(np.float64), f0, t, sr, fft_size=fft_size)
        return ap
    except Exception as e:
        raise RuntimeError(f"pyworld.d4c failed: {e}")

def extract_features(wav_path):
    """
    Extrait les caractéristiques acoustiques avec paramètres COHÉRENTS.
    """
    try:
        # 1. Chargement audio
        y, _ = librosa.load(wav_path, sr=SR, mono=True)
        y = y.astype(np.float64)
        print(f"  -> Audio chargé: {len(y)} échantillons, SR={SR}")

        # 2. Extraction WORLD avec FFT_SIZE COHÉRENT
        f0, t = safe_harvest(y, SR, FRAME_PERIOD)
        sp = safe_cheaptrick(y, f0, t, SR, FFT_SIZE)
        ap = safe_d4c(y, f0, t, SR, FFT_SIZE)
        
        print(f"  -> Features WORLD extraites:")
        print(f"     F0: {f0.shape}, SP: {sp.shape}, AP: {ap.shape}")

        # 3. MCEP statique
        mcep_static = encode_sp_to_mcep(sp, dim=MCEP_DIM)

        # 4. Deltas
        mcep_delta, mcep_double_delta = compute_deltas(mcep_static, width=9)
        
        # 5. MCEP complet
        mcep_full = np.hstack([mcep_static, mcep_delta, mcep_double_delta])
        print(f"  -> MCEP full: {mcep_full.shape}")

        # 6. Traitement F0
        vuv = (f0 > 0).astype(np.int32)
        with np.errstate(divide='ignore'):
            logf0 = np.where(vuv == 1, np.log(f0), np.nan)

        # Interpolation F0
        def interp_logf0(logf0):
            x = np.arange(len(logf0))
            good = np.isfinite(logf0)
            if np.all(~good) or np.all(good):
                return logf0.copy()
            xp = x[good]
            fp = logf0[good]
            return np.interp(x, xp, fp)

        logf0_interp = interp_logf0(logf0)
        logf0_interp_aligned = logf0_interp[:, np.newaxis]

        return {
            'mcep': mcep_static,
            'mcep_full': mcep_full,
            'logf0': logf0,
            'logf0_interp': logf0_interp_aligned,
            'vuv': vuv,
            'f0': f0,
            'ap': ap,
            'sp': sp,
            't': t,
            'sr': SR,
            'fft_size': FFT_SIZE
        }

    except Exception as e:
        print(f"  [ERREUR] Échec extraction features: {e}")
        raise

def synthesize_with_world(f0, sp, ap, sr, frame_period):
    """
    Synthétise le signal audio avec vérification des dimensions.
    """
    # Vérification de cohérence des dimensions
    if sp.shape[1] != ap.shape[1]:
        print(f"  [CORRECTION] Ajustement dimensions: SP{sp.shape} vs AP{ap.shape}")
        # Ajuster à la dimension la plus petite
        min_dim = min(sp.shape[1], ap.shape[1])
        sp = sp[:, :min_dim]
        ap = ap[:, :min_dim]
    
    synthesized_y = pw.synthesize(f0, sp, ap, sr, frame_period=frame_period)
    return synthesized_y

# ====================================================================
## Fonction Principale du Script
# ====================================================================

def run_analysis_synthesis_cycle(wav_path_in, output_dir, filename_prefix):
    """
    Exécute le cycle complet avec gestion robuste des dimensions.
    """

    base_filename = os.path.basename(wav_path_in)
    output_wav_path = os.path.join(output_dir, f"{filename_prefix}_{base_filename}")

    print("=" * 60)
    print(f"TEST DE COHÉRENCE MCEP - Dimensions corrigées")
    print(f"Source: {wav_path_in}")
    print(f"FFT_SIZE: {FFT_SIZE}")
    print("=" * 60)

    try:
        # 1. Extraction des features
        print("\n1. EXTRACTION features...")
        features = extract_features(wav_path_in)

        f0_hz = features['f0']
        ap = features['ap']
        mcep_static = features['mcep']
        fft_size = features['fft_size']
        sp_original = features['sp']
        
        print(f"  ✓ Dimensions originales:")
        print(f"     SP: {sp_original.shape}, AP: {ap.shape}")
        print(f"     MCEP: {mcep_static.shape}")

        # 2. Reconstruction spectrale
        print("\n2. RECONSTRUCTION SP → MCEP → SP...")
        sp_reconstructed = decode_mcep_to_sp(mcep_static, fft_size)
        print(f"  ✓ SP reconstruit: {sp_reconstructed.shape}")

        # Vérification finale des dimensions
        if sp_reconstructed.shape[1] != ap.shape[1]:
            print(f"  [AJUSTEMENT] Harmonisation dimensions SP/AP")
            min_dim = min(sp_reconstructed.shape[1], ap.shape[1])
            sp_reconstructed = sp_reconstructed[:, :min_dim]
            ap = ap[:, :min_dim]
            print(f"  ✓ Dimensions ajustées: SP{sp_reconstructed.shape}, AP{ap.shape}")

        # Calcul de l'erreur
        mse = np.mean((sp_original[:, :sp_reconstructed.shape[1]] - sp_reconstructed) ** 2)
        print(f"  ✓ Erreur reconstruction (MSE): {mse:.6f}")

        # 3. Synthèse audio
        print("\n3. SYNTHÈSE audio...")
        synthesized_signal = synthesize_with_world(f0_hz, sp_reconstructed, ap, SR, FRAME_PERIOD)
        
        # 4. Normalisation
        normalized_signal = normalize_audio(synthesized_signal)

        # 5. Sauvegarde
        print("\n4. SAUVEGARDE...")
        os.makedirs(output_dir, exist_ok=True)
        output_signal_int16 = (normalized_signal * 32767).astype(np.int16)
        wavfile.write(output_wav_path, SR, output_signal_int16)

        print("\n" + "=" * 60)
        print("✅ TEST RÉUSSI - Synthèse accomplie")
        print(f"   Fichier: {output_wav_path}")
        print(f"   Qualité MSE: {mse:.6f}")
        print("=" * 60)
        
        return True, mse

    except Exception as e:
        print(f"\n❌ [ERREUR] {e}")
        import traceback
        traceback.print_exc()
        return False, None

# ====================================================================
## ▶️ Exécution Principale
# ====================================================================

if __name__ == '__main__':
    print("=== SCRIPT 0 - Test de cohérence MCEP (Dimensions corrigées) ===")
    
    if not os.path.exists(TEST_WAV_PATH):
        print(f"\n Fichier test non trouvé: {TEST_WAV_PATH}")
        print("Veuillez mettre à jour TEST_WAV_PATH.")
        sys.exit(1)

    success, mse = run_analysis_synthesis_cycle(TEST_WAV_PATH, OUTPUT_WAV_DIR, OUTPUT_PREFIX)

    if success:
        print(f"\n Test terminé avec succès!")
        print(f"   MSE: {mse:.6f}")
        print(f"   Prochaine étape: Lancer script 1 pour extraction complète.")
    else:
        print("\n Échec du test.")