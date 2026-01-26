# Fichier: metrics.py

from tensorflow.keras import backend as K

def dice_coeff(y_true, y_pred, smooth=1e-6):
    """
    Calcule le Coefficient de Dice.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    intersection = K.sum(y_true_f * y_pred_f)
    dice = (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)
    
    return dice

def iou_metric(y_true, y_pred, smooth=1e-6):
    """
    Calcule la métrique IoU (Intersection over Union).
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    intersection = K.sum(K.abs(y_true_f * y_pred_f))
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou

def dice_loss(y_true, y_pred):
    """
    Calcule la perte de Dice, qui est 1 - le coefficient de Dice.
    C'est une excellente fonction de perte pour les ensembles de données déséquilibrés.
    """
    return 1 - dice_coeff(y_true, y_pred)