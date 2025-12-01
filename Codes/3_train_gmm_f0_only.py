
import os
import glob
import numpy as np
import joblib
import sys
from sklearn.mixture import GaussianMixture
import subprocess

# ==================== INSTALLATION AUTOMATIQUE DTW =====================
def install_dtw():
    """Tente d'installer dtw-python automatiquement"""
    print("🔧 Tentative d'installation automatique de dtw-python...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "dtw-python"])
        print("✅ dtw-python installé avec succès!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Échec de l'installation automatique.")
        print("💡 Veuillez installer manuellement: pip install dtw-python")
        return False

# ==================== TRY DTW =====================
DTW_OK = False
try:
    from dtw import dtw as real_dtw
    DTW_OK = True
    print("✅ DTW-python trouvé → utilisation du vrai DTW.")
except ImportError:
    print("❌ DTW-python absent.")
    if install_dtw():
        try:
            from dtw import dtw as real_dtw
            DTW_OK = True
            print("✅ DTW-python importé après installation!")
        except ImportError:
            DTW_OK = False
    else:
        print("\n SOLUTIONS:")
        print("1. Exécutez: pip install dtw-python")
        print("2. Redémarrez votre environnement Python après installation")
        sys.exit(1)

# ==================== PARAMÈTRES COHÉRENTS =====================
MCEP_STATIC_DIM = 24
N_COMPONENTS = 64

SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'

# Thabbet l'chemin mta3ek
BASE_DATA_DIR = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion"
CACHE_FEATS_DIR = 'cache_feats/'

MODEL_PATH = f"gmm_map_{SOURCE_EMOTION}_to_{TARGET_EMOTION}_{N_COMPONENTS}comp_logf0_2dim.pkl"

# ==================== FONCTIONS DE CHARGEMENT =====================
def load_f0_features(npz_path):
    """
    Charge les features nécessaires pour l'entraînement F0 : mcep (pour DTW),
    logf0_interp, et vuv (voisé/non-voisé).
    """
    try:
        d = np.load(npz_path)
    except Exception as e:
        print(f"[ERREUR] impossible de charger {npz_path} : {e}")
        return None, None, None

    if 'mcep' not in d or 'logf0_interp' not in d or 'vuv' not in d:
        print(f"[ERREUR] clés manquantes dans {os.path.basename(npz_path)}")
        return None, None, None

    mcep = d['mcep']                # (T, 24) - utilisé pour le DTW
    logf0_interp = d['logf0_interp'] # (T, 1) - F0 interpolé (log)
    vuv = d['vuv']                  # (T,) - masque voisé/non voisé

    if mcep.shape[1] != MCEP_STATIC_DIM:
        print(f"[ERREUR] mcep statique a {mcep.shape[1]} dims, attendu {MCEP_STATIC_DIM}.")
        return None, None, None
    
    # Vérification de la forme logf0_interp
    if len(logf0_interp.shape) == 1:
        logf0_interp = logf0_interp[:, np.newaxis]

    return mcep, logf0_interp, vuv

# ==================== ALIGNEMENT DTW RÉEL (MCEP) =====================
def dtw_align(src_mcep_static, tgt_mcep_static):
    """
    Alignement DTW RÉEL sur MCEP statiques (24 dims).
    Même algorithme que script 2 pour cohérence.
    """
    Tsrc, Ttgt = src_mcep_static.shape[0], tgt_mcep_static.shape[0]
    
    print(f"    DTW F0: {Tsrc} frames source → {Ttgt} frames target")
    
    # DTW RÉEL avec paramètres optimisés
    alignment = real_dtw(
        src_mcep_static, 
        tgt_mcep_static, 
        dist_method='euclidean',
        step_pattern='symmetric2',
        open_end=False,
        open_begin=False
    )
    
    # Statistiques d'alignement
    warp_path = np.column_stack([alignment.index1, alignment.index2])
    dist_normalized = alignment.normalizedDistance
    print(f"    Chemin DTW: {len(warp_path)} points, distance: {dist_normalized:.4f}")
    
    return np.array(alignment.index1), np.array(alignment.index2)

# ==================== CHARGEMENT PAIRS ALIGNÉES F0 AVEC DTW RÉEL =====================
def load_parallel_f0_pairs(src_label, tgt_label, base_dir, cache_dir):
    X_all = [] # Source logF0
    Y_all = [] # Target logF0

    # Vérifications initiales
    if not os.path.exists(cache_dir):
        print(f"[FATAL] Cache '{cache_dir}' non trouvé. Lancez script 1 d'abord.")
        return None, None

    wav_list = glob.glob(os.path.join(base_dir, src_label, "*.wav"))
    if len(wav_list) == 0:
        print(f"[ERREUR] Aucun wav trouvé pour {src_label}")
        return None, None

    print(f"\n Recherche de {len(wav_list)} fichiers source pour alignement F0 DTW…")
    matched_count = 0
    skipped_count = 0
    voiced_stats = []

    for i, wav_path in enumerate(wav_list):
        # Troncature cohérente avec scripts précédents
        base_full = os.path.basename(wav_path).replace(".wav", "")
        base_id = base_full[:-2]  # TRONCATURE APPLIQUÉE
        
        src_npz = os.path.join(cache_dir, f"{src_label}_{base_id}.npz")
        tgt_npz = os.path.join(cache_dir, f"{tgt_label}_{base_id}.npz")

        if not os.path.exists(src_npz) or not os.path.exists(tgt_npz):
            skipped_count += 1
            if matched_count == 0 and skipped_count < 5:
                print(f"    [SKIP] Fichiers NPZ manquants: {os.path.basename(src_npz)}")
            continue

        # Chargement features
        src_mcep, src_f0, src_vuv = load_f0_features(src_npz)
        tgt_mcep, tgt_f0, tgt_vuv = load_f0_features(tgt_npz)
        
        if src_mcep is None or tgt_mcep is None:
            skipped_count += 1
            continue

        # Vérification longueur minimale pour DTW
        if src_mcep.shape[0] < 10 or tgt_mcep.shape[0] < 10:
            skipped_count += 1
            continue

        print(f"  [{i+1}/{len(wav_list)}] Alignement F0 DTW: {base_id}")
        
        # 1. ALIGNEMENT DTW RÉEL sur MCEP statiques
        idx_s, idx_t = dtw_align(src_mcep, tgt_mcep)

        # 2. Appliquer le chemin DTW sur logF0
        src_aligned = src_f0[idx_s, :]
        tgt_aligned = tgt_f0[idx_t, :]
        
        # 3. CRITIQUE : Filtrer par les frames voisées COMMUNES
        src_vuv_aligned = src_vuv[idx_s]
        tgt_vuv_aligned = tgt_vuv[idx_t]
        
        common_voiced_mask = (src_vuv_aligned == 1) & (tgt_vuv_aligned == 1)
        n_common_voiced = np.sum(common_voiced_mask)
        voiced_stats.append(n_common_voiced)
        
        if n_common_voiced < 10:
            print(f"    [SKIP] Trop peu de frames voisées communes: {n_common_voiced}")
            skipped_count += 1
            continue
            
        # Appliquer le masque voisé
        src_final = src_aligned[common_voiced_mask, :]
        tgt_final = tgt_aligned[common_voiced_mask, :]

        # Vérification cohérence finale
        if src_final.shape[0] != tgt_final.shape[0]:
            print(f"    [ERREUR] Incohérence dimensions après filtrage")
            skipped_count += 1
            continue

        X_all.append(src_final)
        Y_all.append(tgt_final)
        matched_count += 1
        
        if matched_count % 5 == 0:
            print(f"    ✓ {matched_count} paires F0 alignées...")

    # Résumé statistique
    print(f"\n RÉSUMÉ ALIGNEMENT F0:")
    print(f"   Paires F0 chargées: {matched_count}")
    print(f"   Fichiers ignorés: {skipped_count}")
    
    if voiced_stats:
        print(f"   Statistiques frames voisées:")
        print(f"     - Moyenne: {np.mean(voiced_stats):.1f} frames/paire")
        print(f"     - Min/Max: {np.min(voiced_stats)} / {np.max(voiced_stats)} frames")

    if len(X_all) == 0:
        print("[ERREUR FATALE] aucune paire F0 valide alignée.")
        print("Vérifiez que:")
        print("  1. Les fichiers NPZ contiennent 'logf0_interp' et 'vuv'")
        print("  2. Il y a suffisamment de frames voisées communes")
        return None, None

    # Concatenation finale
    X = np.vstack(X_all)
    Y = np.vstack(Y_all)

    print(f"\n DONNÉES F0 POUR GMM:")
    print(f"   Total frames voisées alignées: {X.shape[0]}")
    print(f"   Dimensions source logF0: {X.shape}")
    print(f"   Dimensions target logF0: {Y.shape}")
    print(f"   Plage F0 source: [{np.exp(X.min()):.1f}, {np.exp(X.max()):.1f}] Hz")
    print(f"   Plage F0 target: [{np.exp(Y.min()):.1f}, {np.exp(Y.max()):.1f}] Hz")

    return X, Y

# ==================== ENTRAÎNEMENT GMM F0 =====================
def train_gmm_f0(X, Y):
    print(f"\n--- ENTRAÎNEMENT GMM F0 (2 dimensions) ---")
    print(f"   {X.shape[0]} frames voisées alignées")
    print(f"   {N_COMPONENTS} composantes gaussiennes")

    # Concaténation source + target F0
    training = np.hstack([X, Y])  # (N, 2)

    # Vérification des données
    if np.any(np.isnan(training)) or np.any(np.isinf(training)):
        print("❌ ERREUR: Données F0 contiennent NaN ou Inf")
        return None

    print(f"   Statistiques F0 d'entraînement:")
    print(f"     Source logF0: mean={X.mean():.3f}, std={X.std():.3f}")
    print(f"     Target logF0: mean={Y.mean():.3f}, std={Y.std():.3f}")

    # Configuration GMM F0
    gmm = GaussianMixture(
        n_components=N_COMPONENTS,
        covariance_type="full",
        max_iter=200,
        tol=1e-6,
        verbose=2,
        random_state=42,
        init_params='kmeans'
    )

    print(" Début de l'entraînement GMM F0...")
    gmm.fit(training)
    
    # Métriques de performance
    print(f"✅ GMM F0 entraîné avec succès!")
    print(f"   Log-likelihood final: {gmm.lower_bound_:.4f}")
    print(f"   Nombre d'itérations: {gmm.n_iter_}")
    print(f"   Convergé: {gmm.converged_}")

    return gmm

# ==================== MAIN =====================
if __name__ == "__main__":
    print(f"\n TRAINING GMM F0: {SOURCE_EMOTION} → {TARGET_EMOTION}")
    print("   Alignement par DTW réel sur MCEP")
    print("   Features: logF0 source (1D) + logF0 target (1D) = 2D")
    print("   Filtrage: frames voisées communes uniquement")

    # 1. Chargement et alignement des paires F0
    X, Y = load_parallel_f0_pairs(
        SOURCE_EMOTION, TARGET_EMOTION,
        BASE_DATA_DIR, CACHE_FEATS_DIR
    )

    if X is None:
        print("❌ ERREUR: Données F0 insuffisantes.")
        sys.exit(1)
        
    if X.shape[0] < N_COMPONENTS:
        print(f"❌ ERREUR: Seulement {X.shape[0]} frames voisées, besoin d'au moins {N_COMPONENTS}.")
        sys.exit(1)

    # 2. Entraînement du GMM F0
    gmm_f0 = train_gmm_f0(X, Y)

    if gmm_f0 is None:
        print("❌ ERREUR: Échec de l'entraînement GMM F0.")
        sys.exit(1)

    # 3. Sauvegarde du modèle
    joblib.dump(gmm_f0, MODEL_PATH)
    print(f"\n Modèle F0 sauvegardé: {MODEL_PATH}")
    print(f"   Taille: {os.path.getsize(MODEL_PATH) / 1024 / 1024:.2f} MB")
    
  