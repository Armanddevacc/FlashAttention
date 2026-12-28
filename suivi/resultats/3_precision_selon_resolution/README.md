# 3. Précision selon la taille de l'image

**Question.** Une image plus grande permet-elle de mieux reconnaître les petits objets (poteaux, feux, panneaux, piétons, cyclistes) ?
**Qui.** Session B, EoMT-L déjà entraîné, 500 images de Cityscapes. **Attention :** SDPA.

![](iou_selon_resolution.png)

| Taille | mIoU (19 classes) | 5 classes visées |
|---|---|---|
| 1024×512 | 79,8 | 70,3 |
| 1536×768 | **82,3** | **75,3** |
| 2048×1024 | 81,3 | 74,2 |
| 2560×1280 | 78,6 | 70,1 |

**Réponse.** Oui jusqu'à 1536×768, non au-delà.
Sur 50 images, naïve et flash donnent le même IoU à 0,01 point près : l'attention change le temps et la mémoire, pas le résultat.
