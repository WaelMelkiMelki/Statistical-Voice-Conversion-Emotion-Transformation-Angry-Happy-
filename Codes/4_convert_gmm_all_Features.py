import os
import glob
import numpy as np
import joblib
import scipy.io.wavfile as wavfile
import librosa
import pyworld as pw
from scipy.interpolate import interp1d
import sys
from sklearn.mixture import GaussianMixture

# ==================== CONFIGURATION =====================
SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'

BASE_DATA_DIR = 'D:/Sofia_Avril2021/Bases de données/Emotion/'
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
    """Charge les modèles GMM entraînés"""
    print("🔍 Chargement des modèles GMM...")
    
    models = {}
    
    # Charger GMM F0
    if os.path.exists(GMM_F0_MODEL_PATH):
        try:
            models['f0'] = joblib.load(GMM_F0_MODEL_PATH)
            print(f"✅ GMM F0 chargé: {GMM_F0_MODEL_PATH}")
        except Exception as e:
            print(f"❌ Erreur chargement GMM F0: {e}")
    else:
        print(f"❌ Modèle F0 non trouvé: {GMM_F0_MODEL_PATH}")
    
    # Charger GMM MCEP
    if os.path.exists(GMM_MCEP_MODEL_PATH):
        try:
            models['mcep'] = joblib.load(GMM_MCEP_MODEL_PATH)
            print(f"✅ GMM MCEP chargé: {GMM_MCEP_MODEL_PATH}")
        except Exception as e:
            print(f"❌ Erreur chargement GMM MCEP: {e}")
    else:
        print(f"❌ Modèle MCEP non trouvé: {GMM_MCEP_MODEL_PATH}")
    
    return models

# ==================== FONCTIONS DE CONVERSION =====================
def convert_f0_with_gmm(gmm_f0, source_logf0):
    """Convertit F0 source vers F0 target using GMM"""
    if gmm_f0 is None:
        print("❌ GMM F0 non disponible")
        return source_logf0
        
    X_source = source_logf0.reshape(-1, 1)
    converted_logf0 = []
    
    for i, src_f0 in enumerate(X_source):
        responsibilities = gmm_f0.predict_proba(np.hstack([src_f0, src_f0]).reshape(1, -1))[0]
        
        converted_val = 0.0
        total_weight = 0.0
        
        for k in range(gmm_f0.n_components):
            if responsibilities[k] > 0.01:
                mean_source = gmm_f0.means_[k, 0]
                mean_target = gmm_f0.means_[k, 1]
                cov_source = gmm_f0.covariances_[k, 0, 0]
                cov_cross = gmm_f0.covariances_[k, 0, 1]
                
                conditional_mean = mean_target + (cov_cross / cov_source) * (src_f0 - mean_source)
                converted_val += responsibilities[k] * conditional_mean
                total_weight += responsibilities[k]
        
        if total_weight > 0:
            converted_logf0.append(converted_val / total_weight)
        else:
            converted_logf0.append(src_f0 + 0.1)  # Fallback
    
    return np.array(converted_logf0).flatten()

def convert_mcep_with_gmm(gmm_mcep, source_mcep_full):
    """Convertit MCEP source vers MCEP target using GMM"""
    if gmm_mcep is None:
        print("❌ GMM MCEP non disponible")
        return source_mcep_full
    
    n_frames = source_mcep_full.shape[0]
    converted_mcep = np.zeros_like(source_mcep_full)
    
    for i in range(n_frames):
        src_frame = source_mcep_full[i, :]
        
        # Préparer le vecteur d'entrée (source + zeros pour target)
        input_vector = np.hstack([src_frame, np.zeros(72)])
        
        # Prédiction par maximum likelihood
        responsibilities = gmm_mcep.predict_proba(input_vector.reshape(1, -1))[0]
        
        converted_frame = np.zeros(72)
        total_weight = 0.0
        
        for k in range(gmm_mcep.n_components):
            if responsibilities[k] > 0.01:
                # Moyennes conditionnelles
                mean_source = gmm_mcep.means_[k, :72]
                mean_target = gmm_mcep.means_[k, 72:]
                
                # Covariances
                cov_source = gmm_mcep.covariances_[k, :72, :72]
                cov_cross = gmm_mcep.covariances_[k, :72, 72:]
                
                # Inversion de matrice avec régularisation
                try:
                    cov_source_inv = np.linalg.pinv(cov_source + 1e-6 * np.eye(72))
                    conditional_mean = mean_target + cov_cross.T @ cov_source_inv @ (src_frame - mean_source)
                    converted_frame += responsibilities[k] * conditional_mean
                    total_weight += responsibilities[k]
                except np.linalg.LinAlgError:
                    continue
        
        if total_weight > 0:
            converted_mcep[i, :] = converted_frame / total_weight
        else:
            converted_mcep[i, :] = src_frame  # Fallback
    
    return converted_mcep

def decode_mcep_to_sp(mcep_static, fft_size):
    """Reconstruit le spectre à partir des MCEP statiques"""
    n_frames = mcep_static.shape[0]
    sp_dim = int(fft_size / 2) + 1
    
    mcep_full = np.zeros((n_frames, sp_dim))
    mcep_full[:, :min(MCEP_DIM, sp_dim)] = mcep_static[:, :min(MCEP_DIM, sp_dim)]
    
    from scipy.fftpack import idct
    logsp_reconstructed = idct(mcep_full, type=2, axis=1, norm='ortho')
    sp_reconstructed = np.exp(logsp_reconstructed)
    
    return sp_reconstructed

# ==================== SYNTHÈSE COMPLÈTE =====================
def synthesize_complete_conversion(wav_path, converted_mcep_full, converted_logf0, output_path):
    """Re-synthétise l'audio avec MCEP et F0 convertis"""
    try:
        # Charger l'audio original
        y, sr = librosa.load(wav_path, sr=SR, mono=True)
        y = y.astype(np.float64)
        
        # Extraire les features WORLD originales pour AP
        f0_original, t = pw.harvest(y, sr, frame_period=FRAME_PERIOD)
        ap = pw.d4c(y, f0_original, t, sr)
        
        # Extraire MCEP statiques convertis (premières 24 dimensions)
        converted_mcep_static = converted_mcep_full[:, :24]
        
        # Reconstruire le spectre à partir des MCEP convertis
        sp_converted = decode_mcep_to_sp(converted_mcep_static, FFT_SIZE)
        
        # Convertir logF0 vers F0 linéaire et appliquer masque V/UV
        converted_f0 = np.exp(converted_logf0)
        vuv_original = (f0_original > 0).astype(np.float64)
        converted_f0 = converted_f0 * vuv_original
        
        # Ajuster les dimensions si nécessaire
        min_frames = min(sp_converted.shape[0], ap.shape[0], len(converted_f0))
        sp_converted = sp_converted[:min_frames, :]
        ap = ap[:min_frames, :]
        converted_f0 = converted_f0[:min_frames]
        
        # Synthèse avec les features converties
        synthesized = pw.synthesize(converted_f0, sp_converted, ap, sr, frame_period=FRAME_PERIOD)
        
        # Normalisation
        max_val = np.max(np.abs(synthesized))
        if max_val > 0:
            synthesized = synthesized * (0.99 / max_val)
        
        # Sauvegarde
        synthesized_int16 = (synthesized * 32767).astype(np.int16)
        wavfile.write(output_path, sr, synthesized_int16)
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur synthèse complète: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==================== CONVERSION COMPLÈTE =====================
def convert_audio_complete(wav_path, models, output_dir, method='complete'):
    """Convertit MCEP et F0 d'un fichier audio"""
    base_name = os.path.basename(wav_path).replace('.wav', '')
    base_id = base_name[:-2]  # Troncature cohérente
    
    print(f"\n🎵 Conversion complète: {base_name}")
    
    # Chemin du fichier NPZ correspondant
    npz_path = os.path.join(CACHE_FEATS_DIR, f"{SOURCE_EMOTION}_{base_id}.npz")
    
    if not os.path.exists(npz_path):
        print(f"❌ Fichier features non trouvé: {npz_path}")
        return False
    
    try:
        # Charger les features originales
        data = np.load(npz_path)
        mcep_full = data['mcep_full']  # (T, 72)
        logf0_interp = data['logf0_interp']
        vuv = data['vuv']
        
        if len(logf0_interp.shape) == 2:
            logf0_interp = logf0_interp.flatten()
        
        print(f"   Frames: {len(logf0_interp)}")
        print(f"   F0 original: [{np.exp(logf0_interp.min()):.1f}, {np.exp(logf0_interp.max()):.1f}] Hz")
        print(f"   MCEP shape: {mcep_full.shape}")
        
        # Conversion F0
        if 'f0' in models and models['f0'] is not None:
            converted_logf0 = convert_f0_with_gmm(models['f0'], logf0_interp)
            print(f"   F0 converti: [{np.exp(converted_logf0.min()):.1f}, {np.exp(converted_logf0.max()):.1f}] Hz")
        else:
            print("   ⚠️  Conversion F0 simple (GMM non disponible)")
            converted_logf0 = logf0_interp * 1.15  # Scaling simple
        
        # Conversion MCEP
        if 'mcep' in models and models['mcep'] is not None:
            converted_mcep_full = convert_mcep_with_gmm(models['mcep'], mcep_full)
            print(f"   MCEP converti: {converted_mcep_full.shape}")
        else:
            print("   ⚠️  MCEP original conservé (GMM non disponible)")
            converted_mcep_full = mcep_full
        
        # Appliquer le masque V/UV sur F0 converti
        converted_logf0 = converted_logf0 * vuv + (1 - vuv) * converted_logf0.min()
        
        # Sauvegarde des features converties
        features_output_path = os.path.join(output_dir, 'features_converted', f"{base_name}_converted.npz")
        os.makedirs(os.path.dirname(features_output_path), exist_ok=True)
        
        np.savez_compressed(
            features_output_path,
            mcep_original=mcep_full,
            mcep_converted=converted_mcep_full,
            f0_original=np.exp(logf0_interp),
            f0_converted=np.exp(converted_logf0),
            vuv=vuv
        )
        
        # Synthèse audio avec features converties
        audio_output_path = os.path.join(output_dir, 'audio', f"{base_name}_converted.wav")
        os.makedirs(os.path.dirname(audio_output_path), exist_ok=True)
        
        success = synthesize_complete_conversion(
            wav_path, converted_mcep_full, converted_logf0, audio_output_path
        )
        
        if success:
            print(f"✅ Conversion complète réussie: {audio_output_path}")
            return True
        else:
            print(f"❌ Échec synthèse complète")
            return False
            
    except Exception as e:
        print(f"❌ Erreur conversion complète: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==================== COMPARAISON DES MÉTHODES =====================
def convert_with_different_methods(wav_path, models, output_dir):
    """Convertit avec différentes méthodes pour comparaison"""
    base_name = os.path.basename(wav_path).replace('.wav', '')
    
    methods = [
        ('f0_only', lambda: convert_f0_only(wav_path, models, output_dir)),
        ('mcep_only', lambda: convert_mcep_only(wav_path, models, output_dir)),
        ('complete', lambda: convert_audio_complete(wav_path, models, output_dir))
    ]
    
    results = {}
    for method_name, conversion_func in methods:
        print(f"\n🔧 Testing {method_name}...")
        success = conversion_func()
        results[method_name] = success
    
    return results

def convert_f0_only(wav_path, models, output_dir):
    """Conversion F0 seulement (MCEP original)"""
    base_name = os.path.basename(wav_path).replace('.wav', '')
    base_id = base_name[:-2]
    
    npz_path = os.path.join(CACHE_FEATS_DIR, f"{SOURCE_EMOTION}_{base_id}.npz")
    
    try:
        data = np.load(npz_path)
        mcep_full = data['mcep_full']
        logf0_interp = data['logf0_interp'].flatten()
        vuv = data['vuv']
        
        # Conversion F0 seulement
        if 'f0' in models:
            converted_logf0 = convert_f0_with_gmm(models['f0'], logf0_interp)
        else:
            converted_logf0 = logf0_interp * 1.15
        
        converted_logf0 = converted_logf0 * vuv + (1 - vuv) * converted_logf0.min()
        
        # Synthèse avec MCEP original et F0 converti
        audio_output_path = os.path.join(output_dir, 'audio', f"{base_name}_f0_only.wav")
        success = synthesize_complete_conversion(wav_path, mcep_full, converted_logf0, audio_output_path)
        
        return success
        
    except Exception as e:
        print(f"❌ Erreur conversion F0 seule: {e}")
        return False

def convert_mcep_only(wav_path, models, output_dir):
    """Conversion MCEP seulement (F0 original)"""
    base_name = os.path.basename(wav_path).replace('.wav', '')
    base_id = base_name[:-2]
    
    npz_path = os.path.join(CACHE_FEATS_DIR, f"{SOURCE_EMOTION}_{base_id}.npz")
    
    try:
        data = np.load(npz_path)
        mcep_full = data['mcep_full']
        logf0_interp = data['logf0_interp'].flatten()
        vuv = data['vuv']
        
        # Conversion MCEP seulement
        if 'mcep' in models:
            converted_mcep_full = convert_mcep_with_gmm(models['mcep'], mcep_full)
        else:
            converted_mcep_full = mcep_full
        
        # Synthèse avec MCEP converti et F0 original
        audio_output_path = os.path.join(output_dir, 'audio', f"{base_name}_mcep_only.wav")
        success = synthesize_complete_conversion(wav_path, converted_mcep_full, logf0_interp, audio_output_path)
        
        return success
        
    except Exception as e:
        print(f"❌ Erreur conversion MCEP seule: {e}")
        return False

# ==================== STATISTIQUES =====================
def analyze_complete_conversion(output_dir):
    """Analyse statistique des conversions complètes"""
    features_dir = os.path.join(output_dir, 'features_converted')
    
    if not os.path.exists(features_dir):
        print("❌ Aucune donnée de conversion à analyser")
        return
    
    feature_files = glob.glob(os.path.join(features_dir, "*.npz"))
    
    if not feature_files:
        print("❌ Aucun fichier de features trouvé")
        return
    
    print(f"\n📊 ANALYSE STATISTIQUE COMPLÈTE ({len(feature_files)} fichiers)")
    
    f0_ratios = []
    mcep_distances = []
    
    for feature_file in feature_files:
        data = np.load(feature_file)
        
        f0_orig = data['f0_original']
        f0_conv = data['f0_converted']
        mcep_orig = data['mcep_original']
        mcep_conv = data['mcep_converted']
        vuv = data['vuv']
        
        # Statistiques F0 (frames voisées seulement)
        voiced_orig = f0_orig[vuv == 1]
        voiced_conv = f0_conv[vuv == 1]
        
        if len(voiced_orig) > 0 and len(voiced_conv) > 0:
            f0_ratio = np.mean(voiced_conv) / np.mean(voiced_orig)
            f0_ratios.append(f0_ratio)
        
        # Distance MCEP (RMSE)
        if mcep_orig.shape == mcep_conv.shape:
            mcep_distance = np.sqrt(np.mean((mcep_orig - mcep_conv) ** 2))
            mcep_distances.append(mcep_distance)
    
    if f0_ratios:
        print(f"   Ratio F0 moyen: {np.mean(f0_ratios):.3f} ± {np.std(f0_ratios):.3f}")
    
    if mcep_distances:
        print(f"   Distance MCEP moyenne: {np.mean(mcep_distances):.4f} ± {np.std(mcep_distances):.4f}")

# ==================== MAIN =====================
def main():
    print(f"🎯 CONVERSION COMPLÈTE: {SOURCE_EMOTION} → {TARGET_EMOTION}")
    print("=" * 60)
    print("📋 Conversion MCEP + F0 avec modèles GMM")
    print("=" * 60)
    
    # Création répertoires de sortie
    os.makedirs(OUTPUT_CONVERSION_DIR, exist_ok=True)
    
    # Chargement modèles
    models = load_models()
    
    if not models:
        print("❌ Aucun modèle chargé. Vérifiez que les GMM sont entraînés.")
        return
    
    # Recherche des fichiers audio source
    source_dir = os.path.join(BASE_DATA_DIR, SOURCE_EMOTION)
    wav_files = glob.glob(os.path.join(source_dir, "*.wav"))
    
    if not wav_files:
        print(f"❌ Aucun fichier WAV trouvé dans {source_dir}")
        return
    
    print(f"\n🔍 {len(wav_files)} fichiers trouvés")
    
    # Conversion des premiers fichiers pour test
    test_files = wav_files[:3]  # Premier 3 fichiers pour test
    
    success_count = 0
    total_count = len(test_files)
    
    print(f"\n🚀 Début des conversions...")
    
    for i, wav_file in enumerate(test_files):
        print(f"\n{'='*50}")
        print(f"[{i+1}/{total_count}] Conversion: {os.path.basename(wav_file)}")
        print(f"{'='*50}")
        
        # Conversion complète
        success = convert_audio_complete(wav_file, models, OUTPUT_CONVERSION_DIR)
        
        # Conversions partielles pour comparaison
        if success:
            print(f"\n🔄 Conversions partielles pour comparaison...")
            convert_f0_only(wav_file, models, OUTPUT_CONVERSION_DIR)
            convert_mcep_only(wav_file, models, OUTPUT_CONVERSION_DIR)
        
        if success:
            success_count += 1
    
    # Analyse statistique
    analyze_complete_conversion(OUTPUT_CONVERSION_DIR)
    
    print(f"\n🎉 CONVERSION TERMINÉE")
    print(f"   Fichiers traités avec succès: {success_count}/{total_count}")
    print(f"   Résultats dans: {OUTPUT_CONVERSION_DIR}")
    print(f"\n📁 Structure des résultats:")
    print(f"   {OUTPUT_CONVERSION_DIR}/audio/              - Fichiers audio convertis")
    print(f"   {OUTPUT_CONVERSION_DIR}/features_converted/ - Features converties (NPZ)")
    print(f"\n🎵 Fichiers générés par conversion:")
    print(f"   *_converted.wav    - Conversion complète (MCEP + F0)")
    print(f"   *_f0_only.wav      - Conversion F0 seulement")
    print(f"   *_mcep_only.wav    - Conversion MCEP seulement")

if __name__ == "__main__":
    main()