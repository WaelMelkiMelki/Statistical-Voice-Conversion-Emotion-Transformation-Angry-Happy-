#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1_features_extract.py (version corrigée et cohérente)
Extraction WORLD -> MCEP (statique) + deltas, logF0 (avec interpolation), V/UV, AP.
COHÉRENT avec script 0_analyse_synthèse.py
"""
import os
import glob
import numpy as np
import pyworld as pw
import librosa
from librosa.feature import delta as compute_delta
from scipy.fftpack import dct
import sys

# ---------------- CONFIGURATION COHÉRENTE avec script 0 ----------------
SR = 16000
FRAME_PERIOD = 5.0          # ms (5.0 ms - COHÉRENT)
MCEP_DIM = 24               # dimension statique
FFT_SIZE = 1024             # Taille FFT COHÉRENTE avec script 0 (1024 au lieu de 2048)
BASE_DATA_DIR = r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Dataset\Emotion"
CACHE_FEATS_DIR = 'cache_feats/'
EMOTION_DIRS = ['Angry', 'Happy']   # Source et Cible

# ---------------- FONCTIONS UTILES COHÉRENTES avec script 0 ----------------
def sp_to_mcep(sp, dim=MCEP_DIM):
    
   
    eps = 1e-8
    logsp = np.log(np.maximum(sp, eps))
   
    mcep = dct(logsp, type=2, axis=1, norm='ortho')[:, :dim]
    return mcep

def safe_harvest(y, sr, frame_period):
   
    try:
        f0, t = pw.harvest(y.astype(np.float64), sr, frame_period=frame_period)
        return f0, t
    except Exception as e:
        raise RuntimeError(f"pyworld.harvest failed: {e}")

def safe_cheaptrick(y, f0, t, sr, fft_size):
   
    try:
        sp = pw.cheaptrick(y.astype(np.float64), f0, t, sr, fft_size=fft_size)
        return sp
    except Exception as e:
        raise RuntimeError(f"pyworld.cheaptrick failed: {e}")

def safe_d4c(y, f0, t, sr, fft_size):
    
    try:
        ap = pw.d4c(y.astype(np.float64), f0, t, sr, fft_size=fft_size)
        return ap
    except Exception as e:
        raise RuntimeError(f"pyworld.d4c failed: {e}")

def interp_logf0(logf0):
    
    x = np.arange(len(logf0))
    good = np.isfinite(logf0)
    
    if np.all(~good):
        return logf0.copy() 
    if np.all(good):
        return logf0.copy()
        
    xp = x[good]
    fp = logf0[good]
    y = np.interp(x, xp, fp)
    
    return y

def extract_features(wav_path):
    
   
    y, sr = librosa.load(wav_path, sr=SR, mono=True)
    if y.dtype != np.float64:
        y = y.astype(np.float64)

   
    f0, t = safe_harvest(y, sr, FRAME_PERIOD)

  
    sp = safe_cheaptrick(y, f0, t, sr, FFT_SIZE)
    ap = safe_d4c(y, f0, t, sr, FFT_SIZE)

   
    mcep = sp_to_mcep(sp, dim=MCEP_DIM)  # (T, MCEP_DIM)

    
    if mcep.shape[0] < 9:
        print(f"  [WARN] Signal trop court ({mcep.shape[0]} frames). Deltas mis à zéro.")
        mcep_delta = np.zeros_like(mcep)
        mcep_double_delta = np.zeros_like(mcep)
    else:
       
        mcep_T = mcep.T
        
       
        mcep_delta_T = compute_delta(mcep_T, width=9)
        mcep_delta = mcep_delta_T.T # Re-transposer à (T, MCEP_DIM)
        
       
        mcep_double_delta_T = compute_delta(mcep_delta_T, width=9)
        mcep_double_delta = mcep_double_delta_T.T # Re-transposer à (T, MCEP_DIM)
        
    
    mcep_full = np.hstack([mcep, mcep_delta, mcep_double_delta]) 

    
    f0 = np.asarray(f0)
   
    vuv = (f0 > 0).astype(np.int32)
    
    
    with np.errstate(divide='ignore'):
        logf0 = np.where(vuv == 1, np.log(f0), np.nan)

   
    logf0_interp = interp_logf0(logf0)
    logf0_interp_aligned = logf0_interp[:, np.newaxis]  # (T, 1) pour DTW

    # Final dict - COHÉRENT avec script 0
    return {
        'mcep': mcep,                  # static (T, MCEP_DIM)
        'mcep_full': mcep_full,        # dynamic (T, 3*MCEP_DIM)
        'f0': f0,                      # raw f0 (T,)
        'logf0': logf0,                # logf0 with NaN on unvoiced (T,)
        'logf0_interp': logf0_interp_aligned, # interpolated logf0 (T, 1) pour l'alignement
        'vuv': vuv,                    # (T,)
        'ap': ap,                      # (T, fft_bins)
        't': t,                        # time axis
        'sr': sr
    }

# ---------------- MAIN ----------------  
if __name__ == '__main__':
    
    if FRAME_PERIOD != 5.0:
        print(f"[ATTENTION] FRAME_PERIOD est réglé à {FRAME_PERIOD} ms. 5.0 ms est la norme recommandée pour la conversion de voix.")
        
    print(f"--- Extraction features WORLD (SR={SR}, FRAME_PERIOD={FRAME_PERIOD}ms, MCEP_DIM={MCEP_DIM}, FFT_SIZE={FFT_SIZE}) ---")
    print("→ COHÉRENT avec script 0_analyse_synthèse.py")
    
    os.makedirs(CACHE_FEATS_DIR, exist_ok=True)

  
    print("[INFO] Les IDs de locuteur seront créés en retirant les 2 derniers caractères du nom du fichier.")
    print("       Exemple: '03a01Wa.wav' → '03a01W'")
    
    for emotion in EMOTION_DIRS:
        wav_files = glob.glob(os.path.join(BASE_DATA_DIR, emotion, '*.wav'))
        if len(wav_files) == 0:
            print(f"[WARN] Aucun .wav trouvé dans {os.path.join(BASE_DATA_DIR, emotion)}. Skip.")
            continue

        print(f"\n--- Traitement émotion: {emotion} ({len(wav_files)} fichiers) ---")
        
        processed_count = 0
        skipped_count = 0
        
        for wav_path in wav_files:
            base_name = os.path.basename(wav_path)
            
            # TRONCATURE DES 2 DERNIERS CARACTÈRES - IMPORTANT pour l'alignement
            base_id = base_name.replace('.wav', '')
            base_id_short = base_id[:-2]   # ← TRONCATURE CRITIQUE
            
            # Nom du fichier NPZ: Angry_03a01W.npz (avec troncature)
            feat_filename = f"{emotion}_{base_id_short}.npz"
            feat_path = os.path.join(CACHE_FEATS_DIR, feat_filename)
            
            if os.path.exists(feat_path):
                # skip existing pour accélérer
                skipped_count += 1
                continue
                
            try:
                # print(f"  -> Extraction: {base_name} → ID: {base_id_short}")
                feats = extract_features(wav_path)

               
                if feats['mcep'].shape[1] != MCEP_DIM:
                    print(f"  [ERREUR] MCEP dimensions incorrectes: {feats['mcep'].shape}")
                    continue
                    
                if feats['mcep_full'].shape[1] != 72:
                    print(f"  [ERREUR] MCEP_FULL dimensions incorrectes: {feats['mcep_full'].shape}")
                    continue

                
                np.savez(
                    feat_path,
                    mcep = feats['mcep'],                  # static (T,24)
                    mcep_full = feats['mcep_full'],        # static + delta + double-delta (T,72)
                    f0 = feats['f0'],
                    logf0 = feats['logf0'],
                    logf0_interp = feats['logf0_interp'],  # (T,1) pour DTW
                    vuv = feats['vuv'],
                    ap = feats['ap'],
                    t = feats['t'],
                    sr = feats['sr']
                )
                
                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"  -> {processed_count} fichiers traités dans {emotion}...")
                    
            except Exception as e:
                print(f"  !!! Erreur lors de l'extraction de {base_id} (ID: {base_id_short}): {e}")
                skipped_count += 1
                continue
                
        print(f"--- {emotion}: {processed_count} nouveaux traités, {skipped_count} ignorés (déjà existants/erreurs) ---")

    print("\n--- Extraction terminée avec cohérence script 0 ---")
    print(f"Les fichiers NPZ sont sauvegardés dans: {CACHE_FEATS_DIR}")
    print("Noms des fichiers: {émotion}_{nom_wav_tronqué_de_2_caractères}.npz")