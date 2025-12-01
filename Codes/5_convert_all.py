import os
import glob
import numpy as np
import joblib
import scipy.io.wavfile as wavfile
import librosa
import pyworld as pw
from scipy.fftpack import idct
from sklearn.mixture import GaussianMixture

# ==================== CONFIGURATION =====================
SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'

# ⚠️⚠️⚠️ METS TON CHEMIN ICI ⚠️⚠️⚠️
BASE_DATA_DIR = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion"

CACHE_FEATS_DIR = 'cache_feats/'
OUTPUT_CONVERSION_DIR = 'conversion_complete_results/'

# Modèles GMM
GMM_F0_MODEL_PATH = f"gmm_map_{SOURCE_EMOTION}_to_{TARGET_EMOTION}_64comp_logf0_2dim.pkl"
GMM_MCEP_MODEL_PATH = f"gmm_map_{SOURCE_EMOTION}_to_{TARGET_EMOTION}_64comp_mcep_144dim.pkl"

# Paramètres audio
SR = 16000
FRAME_PERIOD = 5.0
MCEP_DIM = 24
FFT_SIZE = 1024

# ==================== CHARGEMENT MODÈLES =====================
def load_models():
    print("🔍 Chargement des modèles GMM...")
    models = {}
    if os.path.exists(GMM_F0_MODEL_PATH):
        models['f0'] = joblib.load(GMM_F0_MODEL_PATH)
        print(f"✅ GMM F0 chargé.")
    else:
        print(f"❌ GMM F0 introuvable: {GMM_F0_MODEL_PATH}")

    if os.path.exists(GMM_MCEP_MODEL_PATH):
        models['mcep'] = joblib.load(GMM_MCEP_MODEL_PATH)
        print(f"✅ GMM MCEP chargé.")
    else:
        print(f"❌ GMM MCEP introuvable: {GMM_MCEP_MODEL_PATH}")
        
    return models

# ==================== CONVERSION MCEP (CORRIGÉE 144D) =====================
def convert_mcep_with_gmm_full(gmm_mcep, source_mcep_full):
    """
    Convertit MCEP en utilisant le vecteur complet (72D Source -> 72D Cible)
    Entrée: source_mcep_full (T, 72)
    Sortie: converted_mcep_static (T, 24)
    """
    if gmm_mcep is None:
        print("⚠️ Pas de modèle MCEP, copie de la source.")
        return source_mcep_full[:, :24]
    
    n_frames = source_mcep_full.shape[0]
    converted_mcep_static = np.zeros((n_frames, 24))
    
    for i in range(n_frames):
        src_frame_full = source_mcep_full[i, :] # 72 dimensions
        
        # Vecteur d'entrée: [Source(72), Zeros(72)] = 144 dimensions
        input_vector = np.hstack([src_frame_full, np.zeros(72)])
        
        # Prédiction
        try:
            responsibilities = gmm_mcep.predict_proba(input_vector.reshape(1, -1))[0]
        except Exception as e:
            # Fallback si erreur
            converted_mcep_static[i, :] = src_frame_full[:24]
            continue
        
        converted_frame = np.zeros(24)
        total_weight = 0.0
        
        for k in range(gmm_mcep.n_components):
            if responsibilities[k] > 0.001:
                # Moyennes (144D)
                mean_source = gmm_mcep.means_[k, :72]
                mean_target = gmm_mcep.means_[k, 72:96] # Static target (24D)
                
                # Covariances
                cov_source = gmm_mcep.covariances_[k, :72, :72]
                cov_cross = gmm_mcep.covariances_[k, :72, 72:96]
                
                try:
                    cov_source_inv = np.linalg.pinv(cov_source + 1e-6 * np.eye(72))
                    conditional_mean = mean_target + cov_cross.T @ cov_source_inv @ (src_frame_full - mean_source)
                    converted_frame += responsibilities[k] * conditional_mean
                    total_weight += responsibilities[k]
                except:
                    continue
        
        if total_weight > 0:
            converted_mcep_static[i, :] = converted_frame / total_weight
        else:
            converted_mcep_static[i, :] = src_frame_full[:24]
            
    return converted_mcep_static

# ==================== CONVERSION F0 =====================
def convert_f0_with_gmm(gmm_f0, source_logf0):
    if gmm_f0 is None: 
        return source_logf0 * 1.1 # Fallback simple
        
    X_source = source_logf0.reshape(-1, 1)
    converted_logf0 = []
    
    for src_f0 in X_source:
        try:
            responsibilities = gmm_f0.predict_proba(np.hstack([src_f0, src_f0]).reshape(1, -1))[0]
            val, weight = 0.0, 0.0
            for k in range(gmm_f0.n_components):
                if responsibilities[k] > 0.01:
                    mean_s = gmm_f0.means_[k, 0]
                    mean_t = gmm_f0.means_[k, 1]
                    cov_s = gmm_f0.covariances_[k, 0, 0]
                    cov_cross = gmm_f0.covariances_[k, 0, 1]
                    
                    conditional_mean = mean_t + (cov_cross/cov_s)*(src_f0 - mean_s)
                    val += responsibilities[k] * conditional_mean
                    weight += responsibilities[k]
            
            if weight > 0:
                converted_logf0.append(val/weight)
            else:
                converted_logf0.append(src_f0 + 0.1)
        except:
            converted_logf0.append(src_f0)

    return np.array(converted_logf0).flatten()

# ==================== RECONSTRUCTION & SYNTHÈSE =====================
def decode_mcep_to_sp(mcep_static, fft_size):
    n_frames = mcep_static.shape[0]
    sp_dim = int(fft_size / 2) + 1
    mcep_full = np.zeros((n_frames, sp_dim))
    mcep_full[:, :min(MCEP_DIM, sp_dim)] = mcep_static[:, :min(MCEP_DIM, sp_dim)]
    return np.exp(idct(mcep_full, type=2, axis=1, norm='ortho'))

def synthesize_complete_conversion(wav_path, converted_mcep_static, converted_logf0, output_path):
    try:
        y, sr = librosa.load(wav_path, sr=SR, mono=True)
        y = y.astype(np.float64)
        
        # Extraction des paramètres originaux
        f0_original, t = pw.harvest(y, sr, frame_period=FRAME_PERIOD)
        ap = pw.d4c(y, f0_original, t, sr)
        
        # Reconstruction SP
        sp_converted = decode_mcep_to_sp(converted_mcep_static, FFT_SIZE)
        
        # 🔧 CORRECTION : Alignement des dimensions
        # Prendre le minimum entre toutes les dimensions
        min_frames = min(sp_converted.shape[0], ap.shape[0], len(f0_original), len(converted_logf0))
        
        print(f"      Alignement: SP={sp_converted.shape[0]}, AP={ap.shape[0]}, F0_orig={len(f0_original)}, F0_conv={len(converted_logf0)} → min={min_frames}")
        
        # Tronquer tous les vecteurs à la même longueur
        sp_converted = sp_converted[:min_frames]
        ap = ap[:min_frames]
        f0_original = f0_original[:min_frames]
        converted_logf0 = converted_logf0[:min_frames]
        
        # Reconstruction F0 (Masque Voisé)
        converted_f0 = np.exp(converted_logf0) * (f0_original > 0).astype(np.float64)
        
        # Synthèse
        synthesized = pw.synthesize(converted_f0, sp_converted, ap, sr, frame_period=FRAME_PERIOD)
        
        # Normalisation
        max_val = np.max(np.abs(synthesized))
        if max_val > 0: 
            synthesized = synthesized * (0.99 / max_val)
        
        wavfile.write(output_path, sr, (synthesized * 32767).astype(np.int16))
        return True
    except Exception as e:
        print(f"      ❌ Erreur synthèse: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==================== MAIN =====================
def convert_audio_complete(wav_path, models, output_dir):
    base_name = os.path.basename(wav_path).replace('.wav', '')
    base_id = base_name[:-2]
    npz_path = os.path.join(CACHE_FEATS_DIR, f"{SOURCE_EMOTION}_{base_id}.npz")
    
    if not os.path.exists(npz_path): 
        print(f"⚠️ NPZ manquant pour {base_name}")
        return False
    
    try:
        data = np.load(npz_path)
        mcep_full_original = data['mcep_full'] # 72D
        logf0_interp = data['logf0_interp'].flatten()
        vuv = data['vuv']
        
        print(f"   Traitement: {base_name} (Frames: {len(logf0_interp)})")

        # 1. Conversion F0
        converted_logf0 = convert_f0_with_gmm(models.get('f0'), logf0_interp)
        # Lissage simple post-conversion
        converted_logf0 = converted_logf0 * vuv + (1 - vuv) * converted_logf0.min()
        
        # 2. Conversion MCEP (Full 72D -> Static 24D)
        converted_mcep_static = convert_mcep_with_gmm_full(models.get('mcep'), mcep_full_original)
        
        # 3. Synthèse
        audio_output_path = os.path.join(output_dir, 'audio', f"{base_name}_converted.wav")
        os.makedirs(os.path.dirname(audio_output_path), exist_ok=True)
        
        if synthesize_complete_conversion(wav_path, converted_mcep_static, converted_logf0, audio_output_path):
            print(f"   ✅ Sauvegardé: {audio_output_path}")
            return True
        return False
    except Exception as e:
        print(f"❌ Erreur fichier {base_name}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print(f"🎯 CONVERSION FINALE (CORRIGÉE 144D)")
    os.makedirs(OUTPUT_CONVERSION_DIR, exist_ok=True)
    models = load_models()
    
    source_dir = os.path.join(BASE_DATA_DIR, SOURCE_EMOTION)
    # On prend les 3 premiers fichiers pour tester
    wav_files = glob.glob(os.path.join(source_dir, "*.wav"))[:3] 
    
    print(f"🚀 Démarrage sur {len(wav_files)} fichiers...")
    
    for wav_file in wav_files:
        convert_audio_complete(wav_file, models, OUTPUT_CONVERSION_DIR)
        
    print("\n🎉 Terminé ! Vérifie le dossier 'conversion_complete_results/audio'")