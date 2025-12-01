import os
import glob
import numpy as np
import joblib
from sklearn.mixture import GaussianMixture
from scipy.spatial.distance import cdist
import sys


# ---------------- TRY IMPORT REAL DTW ----------------
try:
    from dtw import dtw as real_dtw
    DTW_OK = True
    print("DTW-python trouvé → utilisation du vrai DTW.")
except ImportError:
    DTW_OK = False
    print("DTW-python absent → fallback en alignement naïf (troncature de longueur).")
    sys.exit(1)  # ← ARRÊT SI DTW NON DISPONIBLE


# ---------------- PARAMÈTRES COHÉRENTS ----------------
MCEP_STATIC_DIM = 24            # mcep statique
MCEP_FULL_DIM = 72              # mcep_full = [stat (24) | Δ (24) | ΔΔ (24)]
PAIR_DIM = MCEP_FULL_DIM * 2    # = 144
N_COMPONENTS = 64

SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'

# Thabbet l'chemin mta3ek
BASE_DATA_DIR = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion"
CACHE_FEATS_DIR   = 'cache_feats/'

MODEL_PATH = f"gmm_map_{SOURCE_EMOTION}_to_{TARGET_EMOTION}_{N_COMPONENTS}comp_mcep_144dim.pkl"


# ---------------- CHARGEMENT FEATURES ----------------
def load_mcep_features(npz_path):
    """
    Charge mcep (statique) et mcep_full (72 dims).
    """
    try:
        d = np.load(npz_path)
    except Exception as e:
        print(f"[ERREUR] impossible de charger {npz_path} : {e}")
        return None, None

    if 'mcep' not in d or 'mcep_full' not in d:
        print(f"[ERREUR] clés manquantes dans {os.path.basename(npz_path)}")
        print("Attendu: 'mcep' et 'mcep_full'")
        return None, None

    mcep = d['mcep']                # (T,24)
    mcep_full = d['mcep_full']      # (T,72)

    # Vérifications de dimensions COHÉRENTES
    if mcep.shape[1] != MCEP_STATIC_DIM:
        print(f"[ERREUR] mcep statique a {mcep.shape[1]} dims, attendu {MCEP_STATIC_DIM}.")
        return None, None
    if mcep_full.shape[1] != MCEP_FULL_DIM:
        print(f"[ERREUR] mcep_full a {mcep_full.shape[1]} dims, attendu {MCEP_FULL_DIM}.")
        return None, None

    return mcep, mcep_full


# ---------------- ALIGNEMENT DTW RÉEL ----------------
def dtw_align(src_mcep_static, tgt_mcep_static):
    """
    Retourne (index_src, index_tgt) selon le vrai DTW.
    """
    Tsrc, Ttgt = src_mcep_static.shape[0], tgt_mcep_static.shape[0]
    
    print(f"    DTW: {Tsrc} frames source → {Ttgt} frames target")
    
    if DTW_OK:
        # DTW RÉEL avec paramètres optimisés pour MCEP
        alignment = real_dtw(
            src_mcep_static, 
            tgt_mcep_static, 
            dist_method='euclidean',
            step_pattern='symmetric2',  # Pattern standard pour VC
            open_end=False,
            open_begin=False
        )
        
        # Statistiques d'alignement
        warp_path = np.column_stack([alignment.index1, alignment.index2])
        print(f"    Chemin DTW: {len(warp_path)} points d'alignement")
        
        return np.array(alignment.index1), np.array(alignment.index2)

    else:
        # Fallback amélioré avec warning
        L = min(Tsrc, Ttgt)
        print(f"    [WARNING] Alignement tronqué à {L} frames (DTW non disponible)")
        return np.arange(L), np.arange(L)


# ---------------- CHARGEMENT PAIRS ALIGNÉES AVEC DTW RÉEL ----------------
def load_parallel_pairs(src_label, tgt_label, base_dir, cache_dir):
    X_src_all = []
    Y_tgt_all = []
    
    # Vérification initiale
    if not os.path.exists(cache_dir):
        print(f"[FATAL] Le répertoire cache '{cache_dir}' n'existe pas.")
        print("Veuillez lancer le script 1 (extraction des features) d'abord.")
        return None, None
    
    if not os.path.exists(os.path.join(base_dir, src_label)):
        print(f"[FATAL] Le répertoire source '{os.path.join(base_dir, src_label)}' n'existe pas.")
        return None, None

    wav_list = glob.glob(os.path.join(base_dir, src_label, "*.wav"))
    if len(wav_list) == 0:
        print(f"[ERREUR] Aucun wav trouvé pour {src_label} dans {os.path.join(base_dir, src_label)}")
        return None, None

    print(f"\n Recherche de {len(wav_list)} fichiers source pour alignement DTW…")
    
    skipped_count = 0
    loaded_count = 0
    dtw_stats = []

    for i, wav_path in enumerate(wav_list):
        # Nom du fichier avec troncature COHÉRENTE
        base_full = os.path.basename(wav_path).replace(".wav", "")
        base_id = base_full[:-2]  # Troncature des 2 derniers caractères
            
        src_npz = os.path.join(cache_dir, f"{src_label}_{base_id}.npz")
        tgt_npz = os.path.join(cache_dir, f"{tgt_label}_{base_id}.npz")

        if not os.path.exists(src_npz):
            print(f"    [SKIP] Fichier source manquant: {os.path.basename(src_npz)}")
            skipped_count += 1
            continue
        if not os.path.exists(tgt_npz):
            print(f"    [SKIP] Fichier target manquant: {os.path.basename(tgt_npz)}")
            skipped_count += 1
            continue

        # Chargement des features
        src_mcep, src_mcep_full = load_mcep_features(src_npz)
        tgt_mcep, tgt_mcep_full = load_mcep_features(tgt_npz)
        
        if src_mcep is None or tgt_mcep is None:
            skipped_count += 1
            continue

        # Vérification de la longueur minimale pour DTW
        if src_mcep.shape[0] < 10 or tgt_mcep.shape[0] < 10:
            print(f"    [SKIP] {base_id}: séquence trop courte ({src_mcep.shape[0]}, {tgt_mcep.shape[0]})")
            skipped_count += 1
            continue

        print(f"  [{i+1}/{len(wav_list)}] Alignement DTW: {base_id}")
        
        # ALIGNEMENT DTW RÉEL sur MCEP statiques (24 dims)
        idx_s, idx_t = dtw_align(src_mcep, tgt_mcep)
        dtw_stats.append(len(idx_s))

        # Application du chemin DTW sur MCEP complets (72 dims)
        src_aligned = src_mcep_full[idx_s, :]
        tgt_aligned = tgt_mcep_full[idx_t, :]

        # Vérification de cohérence
        if src_aligned.shape[0] != tgt_aligned.shape[0]:
            print(f"    [ERREUR] Incohérence d'alignement: {src_aligned.shape[0]} != {tgt_aligned.shape[0]}")
            skipped_count += 1
            continue

        # Accumulation des paires alignées
        X_src_all.append(src_aligned)
        Y_tgt_all.append(tgt_aligned)
        loaded_count += 1
        
        if loaded_count % 5 == 0:
            print(f"    ✓ {loaded_count} paires alignées...")

    # Résumé statistique
    print(f"\n RÉSUMÉ ALIGNEMENT DTW:")
    print(f"   Paires chargées: {loaded_count}")
    print(f"   Fichiers ignorés: {skipped_count}")
    
    if dtw_stats:
        print(f"   Statistiques DTW:")
        print(f"     - Longueur moyenne chemin: {np.mean(dtw_stats):.1f} frames")
        print(f"     - Longueur min/max: {np.min(dtw_stats)} / {np.max(dtw_stats)} frames")
    
    if len(X_src_all) == 0:
        print("[ERREUR FATALE] aucune paire valide chargée.")
        print("Vérifiez que:")
        print(f"  1. Les fichiers NPZ existent dans '{cache_dir}'")
        print(f"  2. Les noms suivent le pattern: {{émotion}}_{{nom_tronqué_2_chars}}.npz")
        print(f"  3. Les séquences ont une longueur suffisante (>10 frames)")
        return None, None

    # Concatenation finale
    X_src = np.vstack(X_src_all)
    Y_tgt = np.vstack(Y_tgt_all)

    print(f"\n DONNÉES FINALES POUR GMM:")
    print(f"   Total frames alignées: {X_src.shape[0]}")
    print(f"   Dimensions source (X): {X_src.shape} → {X_src.shape[1]}D")
    print(f"   Dimensions target (Y): {Y_tgt.shape} → {Y_tgt.shape[1]}D")
    print(f"   Dimensions paire (X+Y): {X_src.shape[1] + Y_tgt.shape[1]}D (attendu: {PAIR_DIM}D)")

    return X_src, Y_tgt


# ---------------- ENTRAÎNEMENT GMM ----------------
def train_gmm(X_src, Y_tgt, n_components):
    print(f"\n--- ENTRAÎNEMENT GMM MCEP ({PAIR_DIM} dimensions) ---")
    print(f"   {X_src.shape[0]} frames d'entraînement")
    print(f"   {n_components} composantes gaussiennes")

    # Concaténation source + target
    training = np.hstack([X_src, Y_tgt])  # (N, 144)

    if training.shape[1] != PAIR_DIM:
        raise ValueError(f"Dimension incorrecte {training.shape[1]} au lieu de {PAIR_DIM}")

    # Configuration GMM
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type='full',      # Matrices de covariance complètes
        max_iter=200,                # Maximum d'itérations
        tol=1e-6,                    # Tolérance de convergence
        verbose=2,                   # Affichage détaillé
        random_state=42,             # Reproductibilité
        init_params='kmeans'         # Initialisation par k-means
    )
    
    print(" Début de l'entraînement GMM...")
    gmm.fit(training)
    
    # Statistiques d'entraînement
    print(f"✅ GMM entraîné avec succès!")
    print(f"   Log-likelihood final: {gmm.lower_bound_:.4f}")
    print(f"   Nombre d'itérations: {gmm.n_iter_}")
    print(f"   Convergé: {gmm.converged_}")

    return gmm


# ---------------- MAIN ----------------
if __name__ == "__main__":
    print(f"\n TRAINING GMM MCEP: {SOURCE_EMOTION} → {TARGET_EMOTION}")
    print("   Alignement par DTW réel")
    print("   Features: MCEP static (24) + delta (24) + double-delta (24) = 72D")
    print("   Paire: 72D source + 72D target = 144D")

    # Chargement des paires alignées
    X_src, Y_tgt = load_parallel_pairs(
        SOURCE_EMOTION, TARGET_EMOTION,
        BASE_DATA_DIR, CACHE_FEATS_DIR
    )

    if X_src is None:
        print("❌ ERREUR: Données insuffisantes pour l'entraînement.")
        sys.exit(1)
        
    if X_src.shape[0] < N_COMPONENTS:
        print(f"❌ ERREUR: Seulement {X_src.shape[0]} frames, besoin d'au moins {N_COMPONENTS}.")
        sys.exit(1)

    # Entraînement GMM
    gmm = train_gmm(X_src, Y_tgt, N_COMPONENTS)

    # Sauvegarde
    joblib.dump(gmm, MODEL_PATH)
    print(f"\n Modèle sauvegardé: {MODEL_PATH}")
    print(f"   Taille: {os.path.getsize(MODEL_PATH) / 1024 / 1024:.2f} MB")
    
    