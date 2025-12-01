# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 13:56:52 2025

@author: sofia
"""




import numpy as np
import matplotlib.pyplot as plt

# Zid 'r' 9bal l'guillemets
d = np.load(r"C:\Users\wael\OneDrive - SUPCOM\Bureau\SIA\sbj\atelier periode 2\OneDrive_1_03-11-2025\code semain 6 et 7\Codes\cache_feats\Angry_03a01.npz")
print("mcep shape =", d["mcep"].shape)
print("mcep[0,:10] =", d["mcep"][0,:10])     # 10 premières valeurs
print("logf0[0:10] =", d["logf0"][0:10])     # 10 premières valeurs
print("vuv[0:100] =", d["vuv"][0:10]) 
print("ap[0:100] =", d["ap"][0:10]) 