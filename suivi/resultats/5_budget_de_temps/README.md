# 5. À temps égal, naïve contre flash

**Question.** Avec le même temps par image, la taille permise par flash donne-t-elle une meilleure segmentation ?
**Modèle.** EoMT-L entraîné sur Cityscapes, T4, fp16. **Attentions :** naïve et flash (code des auteurs).
**Utilisable :** oui. IoU sur 500 images, calculé avec flash ; naïve et flash coïncident à 0,01 point près sur 50 images.

| Temps naïve / flash | Taille naïve | Taille flash | mIoU | 5 petites classes |
|---|---|---|---|---|
| 159 / 159 ms | 896×448 | 1024×512 | 78,4 → 79,8 | 67,7 → 70,3 |
| 301 / 283 ms | 1024×512 | 1280×640 | 79,8 → 81,4 | 70,3 → 73,8 |
| 452 / 436 ms | 1152×576 | 1472×736 | 80,9 → 82,2 | 72,3 → 75,0 |
| 619 / 506 ms | 1280×640 | 1536×768 | 81,4 → 82,3 | 73,8 → 75,3 |
| 1179 / 506 ms | 1536×768 | 1536×768 | identiques | identiques |

**Vidéo :** `video/comparison.mp4` (stuttgart_02, 1200 images, 17 images/s, naïve 1024×512 contre flash 1280×640, calculée à l'avance).
Pas de vérité terrain : elle montre où les sorties diffèrent, pas laquelle a raison.

Voir aussi `page/index.html` (curseur de budget) et `apercu_zoom_300ms.png`.
