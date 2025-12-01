import numpy as np
import os
import glob
import sys
import math


# Le chemin vers le dossier qui contient les features originales (créées par 1_features_extract).
CACHE_FEATS_DIR = 'cache_feats/' 


SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'

# Seuil pour identifier les frames voisées (Log F0 > 0)
# Les frames non-voisées sont codées par 0 ou des valeurs proches.
VOICED_THRESHOLD = 1e-6 

# ------------------------------------
# FONCTION DE CALCUL
# ------------------------------------

def calculate_logf0_stats(emotion, cache_dir):
    
    print(f"Démarrage du calcul pour l'émotion : {emotion}...")
    
   
    file_pattern = os.path.join(cache_dir, f'{emotion}_*.npz')
    feat_files = glob.glob(file_pattern)

    if not feat_files:
        print(f"Erreur: Aucun fichier trouvé pour '{emotion}' avec le pattern '{file_pattern}'.")
        return None, None
    
    all_logf0_voiced = []
    
    
    for f in feat_files:
        try:
            with np.load(f, allow_pickle=True) as d:
                
                logf0 = d['logf0']
            
            
            logf0_voiced = logf0[logf0 > VOICED_THRESHOLD]
            
            
            all_logf0_voiced.append(logf0_voiced)

        except Exception as e:
            print(f"  Avertissement: Échec du chargement ou du traitement du fichier {os.path.basename(f)}: {e}")
            continue

    if not all_logf0_voiced:
        print(f"Erreur: Aucune donnée voisée valide n'a été collectée pour {emotion}.")
        return None, None

    
    logf0_data = np.concatenate(all_logf0_voiced)
    
    mu = np.mean(logf0_data)
    sigma = np.std(logf0_data)
    
    print(f"  Statistiques complétées. Nombre total de frames voisées: {len(logf0_data)}")
    
    return mu, sigma

# ------------------------------------
# EXÉCUTION PRINCIPALE
# ------------------------------------

if __name__ == '__main__':
    
    # Calculer les statistiques source (Angry)
    mu_src, std_src = calculate_logf0_stats(SOURCE_EMOTION, CACHE_FEATS_DIR)
    
    # Calculer les statistiques cible (Happy)
    mu_tgt, std_tgt = calculate_logf0_stats(TARGET_EMOTION, CACHE_FEATS_DIR)

    print("\n" + "="*50)
    print("STATISTIQUES F0 (Log F0) POUR CONVERSION")
    print("="*50)

    if mu_src is not None and mu_tgt is not None:
        print(f"\nÉmotion Source ({SOURCE_EMOTION}) :")
        print(f"MU_LOGF0_SOURCE = {mu_src:.4f}")
        print(f"STD_LOGF0_SOURCE = {std_src:.4f}")

        print(f"\nÉmotion Cible ({TARGET_EMOTION}) :")
        print(f"MU_LOGF0_TARGET = {mu_tgt:.4f}")
        print(f"STD_LOGF0_TARGET = {std_tgt:.4f}")
        
        print("\n" + "="*50)
        print("COPIEZ LES VALEURS CI-DESSUS DANS '5_f0_conversion.py'")
        print("="*50)
    else:
        print("Le calcul des statistiques a échoué. Vérifiez vos chemins et vos fichiers .npz.")