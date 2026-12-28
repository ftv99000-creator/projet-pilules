"""Contenu éditorial du rapport académique, partagé entre PDF et Word."""

def P(s): return ('p', s)
def H(s): return ('h', s)
def F(name, caption, height): return ('fig', name, caption, height)
def T(headers, rows): return ('table', headers, rows)
def L(items): return ('list', items)

PAGES = [
('Résumé', [
 P("Ce projet étudie la détection, le comptage et la classification de comprimés et de capsules à partir d’images. La chaîne de traitement associe prétraitement, segmentation, extraction de contours, mesures géométriques et classification par un comité de perceptrons multicouches. Une interface Streamlit présente les résultats et les étapes intermédiaires."),
 P("Sur neuf photographies réelles retenues parce que leur comptage était correct, le système compte 36 objets sur 36. Ce résultat décrit une sélection et ne permet pas d’estimer la performance générale. Une évaluation sur cinq images externes de MEDISEG-Deploy donne une erreur absolue moyenne de 2,6 objets par image et un score F1 de détection de 0,395 à un seuil d’IoU de 0,5. Ces résultats mettent en évidence les limites de la généralisation à de nouveaux fonds et éclairages."),
 P("Les annotations externes portent sur les médicaments et non sur les formes. Une matrice de confusion des formes ne peut donc pas être établie à partir de ce jeu sans annotation complémentaire. Les perspectives concernent la constitution d’un jeu indépendant, l’amélioration de la segmentation et la mesure séparée du comptage et de la classification."),
 P("Mots-clés : vision par ordinateur, segmentation, comptage, morphologie, classification, validation externe."),
 H('Abstract'),
 P("This project investigates pill detection, counting and shape classification from photographs. The pipeline combines image preprocessing, segmentation, geometric features and an ensemble of multilayer perceptrons. A Streamlit interface displays detections and intermediate processing steps."),
 P("Nine selected real photographs yielded 36 correct counts out of 36 objects. This selected sample cannot establish general performance. On five external MEDISEG-Deploy images, mean absolute counting error was 2.6 and detection F1 was 0.395 at an IoU threshold of 0.5. External annotations identify medicines rather than shapes, so shape classification could not be evaluated independently."),
 P('Keywords: computer vision, segmentation, counting, shape classification, external validation.')]),
('Table des matières', [
 L(['Résumé et abstract · 2', 'Table des matières · 3', 'Chapitre 1 — Contexte et objectifs · 4', 'Chapitre 2 — État de l’art et technologies · 5', 'Données et périmètre expérimental · 6', 'Chapitre 3 — Méthodologie · 7', 'Segmentation et séparation · 8', 'Mesures et classification · 9', 'Protocole d’évaluation · 10', 'Chapitre 4 — Réalisation et résultats · 11', 'Étapes de traitement · 12', 'Masques et mesures · 13', 'Résultats sur les neuf photos sélectionnées · 14', 'Évaluation externe · 15', 'Chapitre 5 — Discussion · 16', 'Limites et perspectives · 17', 'Conclusion · 18', 'Bibliographie · 19', 'Annexe et reproduction · 20']),
 H('Repères des figures'),
 P('Figure 1 — Chaîne de traitement (7). Figures 2 à 6 — Interface, seuillages, comparaison, masques et mesures (11–13). Figure 7 — Comptages (14). Figure 8 — Diagnostic externe (16). Figure 9 — Vue complémentaire (20).')]),
('Chapitre 1 — Contexte et objectifs', [
 H('1.1 Contexte'),
 P("Le comptage visuel de comprimés peut être long et sensible aux erreurs lorsque les objets sont nombreux ou proches. L’analyse d’images propose une assistance en localisant chaque objet puis en agrégeant les détections. Les difficultés proviennent notamment des ombres, des reflets, des inscriptions, de la perspective et du contact entre objets."),
 H('1.2 Problématique'),
 P("Comment localiser et compter des objets de formes différentes sur une photographie, tout en distinguant les catégories ronde, ovale et capsule ? La réponse doit être évaluée sur des images dont les conditions sont documentées. Un total correct peut masquer une détection manquée compensée par une fausse détection."),
 H('1.3 Objectifs'),
 P("Le premier objectif consiste à produire des contours exploitables et un décompte par image. Le deuxième consiste à associer à chaque contour une catégorie de forme à partir de mesures géométriques. Le troisième consiste à rendre les étapes visibles pour faciliter le diagnostic des erreurs et la vérification humaine."),
 H('1.4 Périmètre'),
 P("Le système reconnaît des catégories géométriques. Il ne détermine ni la substance active, ni le dosage, ni la conformité d’un médicament. Les résultats sont expérimentaux et ne doivent pas servir seuls à une décision médicale. Le rapport distingue les observations sur les images sélectionnées des résultats obtenus sur une source externe.")]),
('Chapitre 2 — État de l’art et technologies', [
 H('2.1 Segmentation par intensité'),
 P("Un seuillage transforme une image en masque binaire. Un seuil fixe est simple mais dépend de l’éclairage. La méthode d’Otsu choisit un seuil à partir de la distribution des intensités [1]. Un seuillage adaptatif estime un seuil local et peut mieux suivre les variations de luminosité. Les inscriptions et les ombres peuvent néanmoins créer des trous ou des régions parasites."),
 H('2.2 Contours et géométrie'),
 P("Les gradients signalent les variations d’intensité. Le détecteur de Canny combine lissage, estimation des gradients et sélection des contours [2]. Les opérations morphologiques peuvent supprimer de petits éléments et combler certaines discontinuités. Les fonctions de contours et de mesures d’OpenCV fournissent notamment aire, périmètre et rectangle englobant [3]."),
 H('2.3 Classification et interface'),
 P("Une règle géométrique fondée sur le rapport des axes est interprétable, mais les frontières entre formes peuvent être ambiguës. Un perceptron multicouche apprend une combinaison de caractéristiques à partir d’exemples étiquetés [4]. Le projet agrège les probabilités de plusieurs petits réseaux. Streamlit permet de présenter les images, les mesures et les décomptes dans une application interactive [5]."),
 P("Ces composants répondent à des problèmes distincts. La qualité de la classification dépend de la qualité des contours fournis en amont.")]),
('2.5 Données et périmètre expérimental', [
 P("Les caractéristiques de forme utilisées pour l’apprentissage proviennent du jeu Shape_Medicine [6]. Le projet regroupe les exemples en trois catégories. Le rapprochement entre l’étiquette « tablet » et la classe ronde est une convention du projet et peut introduire des ambiguïtés."),
 T(['Classe du projet', 'Exemples de caractéristiques'], [['Ronde', '47'], ['Ovale', '88'], ['Capsule', '77'], ['Total', '212']]),
 P("Le protocole de classification prévoit un découpage par image source lorsque cette information est disponible. Les variantes d’une même photographie doivent rester dans le même ensemble afin de limiter les fuites entre apprentissage et validation. Le modèle final peut ensuite être réentraîné sur toutes les données disponibles."),
 H('2.6 Deux ensembles d’observation'),
 P("Les neuf photos réelles présentées au chapitre 4 ont été retenues après vérification du comptage. Elles illustrent des cas réussis et ne constituent pas un test indépendant. La source externe MEDISEG-Deploy [7] apporte cinq images de la partition query avec des boîtes de référence. Elles ont été évaluées sans réglage des méthodes sur cette partition."),
 P("Les annotations de MEDISEG décrivent des médicaments, sans étiquettes de forme compatibles avec les trois classes du projet. Elles permettent de mesurer la localisation et le comptage, mais pas la justesse de la classification géométrique. Les cinq scènes peuvent être corrélées et restent insuffisantes pour une estimation générale.")]),
('Chapitre 3 — Méthodologie', [
 H('3.1 Architecture du traitement'),
 P("L’image couleur est chargée puis analysée pour produire des régions candidates. Les contours retenus sont mesurés et classés. Le résultat comprend une image annotée, un tableau de mesures et un décompte par classe. Les étapes intermédiaires servent à examiner les erreurs de segmentation."),
 F('pipeline.png', 'Figure 1 — Chaîne de traitement du projet.', 110),
 H('3.2 Prétraitement'),
 P("Un filtre gaussien réduit les variations locales de faible amplitude. Le programme calcule notamment une image en niveaux de gris et le canal de saturation de l’espace HSV. Ces représentations permettent de comparer plusieurs seuils [3]. Leur pertinence dépend du contraste entre les objets et le fond."),
 P("Dans la méthode locale, une estimation lissée du fond est soustraite à l’image. L’écart maximal absolu entre les canaux fournit une carte de contraste. Un seuil issu d’Otsu, avec un minimum de contraste, sélectionne les régions candidates. Une vérification de polarité et une suppression heuristique des ombres limitent certains halos.")]),
('3.3 Segmentation et séparation', [
 P("La méthode multiseuil combine des propositions de contours obtenues par plusieurs traitements. Les seuils globaux, adaptatifs et les gradients fournissent des informations complémentaires. Les régions candidates sont filtrées selon leur taille et leur géométrie. Des propositions peuvent toutefois correspondre à des inscriptions ou à des éléments du fond."),
 H('3.4 Séparation des objets proches'),
 P("La méthode de séparation construit un masque local puis examine les composantes connexes. Pour une région susceptible de contenir plusieurs objets, la transformée de distance mesure l’éloignement de chaque pixel du fond. Des zones proches des maxima servent de marqueurs pour une séparation de type watershed [3]."),
 P("Le programme contrôle la convexité des pièces obtenues et peut conserver la région initiale lorsque la séparation paraît peu plausible. Une enveloppe convexe peut remplir des creux dus aux inscriptions. Cette régularisation stabilise certaines mesures, mais risque de modifier la silhouette lorsque deux objets sont proches."),
 H('3.5 Limites des heuristiques'),
 P("Une ombre sombre attenante à un objet clair peut être supprimée selon le contraste local. À l’inverse, une boîte, un reflet ou une texture peuvent être retenus comme objets. Les paramètres de taille dépendent de la résolution et de la place occupée par les comprimés. Ils doivent être étudiés sur des images de développement distinctes du test final.")]),
('3.6 Mesures et classification', [
 P("Pour un contour d’aire A et de périmètre P, la circularité est C = 4πA/P². Le rapport de forme compare le grand et le petit côté du rectangle englobant. L’étendue est le rapport entre l’aire du contour et celle de ce rectangle. Ces mesures dépendent de la discrétisation et de l’orientation [3]."),
 H('Exemple de calcul'),
 P("La figure 6 indique pour le premier objet A = 31 137 pixels², P = 626,6956 pixels et une circularité affichée de 0,9963. Le calcul 4π × 31 137 / 626,6956² donne environ 0,996. Un rapport de 1 et une étendue de 0,7942 sont compatibles avec un contour presque circulaire dans ce cas."),
 P("L’étendue théorique d’un disque dans son carré englobant vaut π/4 ≈ 0,785. La différence avec la mesure affichée dépend notamment de la convention de contour et de boîte. Les pixels² décrivent une aire dans l’image et ne donnent pas une taille physique sans étalonnage."),
 H('Comité de réseaux'),
 P("Le modèle normalise les caractéristiques puis combine dix MLP à une couche cachée de huit neurones [4]. La classe de probabilité moyenne maximale est retenue. La valeur « proba » de l’interface est un score du modèle. Elle ne mesure pas le taux de réussite sur de nouvelles images et sa calibration n’a pas été établie ici.")]),
('3.7 Protocole d’évaluation', [
 P("Pour chaque image, l’erreur absolue est |N prédit − N réel|. L’erreur absolue moyenne, ou MAE, est la moyenne de ces erreurs. Le taux de comptages exacts est la proportion d’images pour lesquelles les deux nombres sont égaux. Ces indicateurs ne vérifient pas la position des objets."),
 P("La localisation est évaluée avec l’intersection sur l’union, ou IoU. Pour deux boîtes, elle correspond à l’aire de leur intersection divisée par l’aire de leur union. Le script maximise d’abord le nombre de paires d’IoU au moins égale à 0,5, puis la somme des IoU pour départager les associations."),
 T(['Indicateur', 'Définition'], [['Précision', 'VP / (VP + FP)'], ['Rappel', 'VP / (VP + FN)'], ['F1', '2 VP / (2 VP + FP + FN)']]),
 P("VP désigne les détections associées à une référence, FP les détections sans correspondance et FN les références non retrouvées. Pour l’essai externe, VP = 16, FP = 25 et FN = 24. Le score F1 vaut 32/81 ≈ 0,395. Les scores sont agrégés sur les objets des cinq images."),
 P("Une matrice de confusion des formes exigerait une étiquette de forme de référence pour chaque objet et une association aux prédictions. Cette information n’étant pas disponible dans les annotations externes, aucune matrice de formes n’est calculée.")]),
('Chapitre 4 — Réalisation et résultats', [
 H('4.1 Interface de visualisation'),
 P("L’application affiche le total et les nombres par forme, puis juxtapose l’image d’origine et l’image annotée. Les contours et les identifiants permettent de vérifier visuellement les objets retenus. La figure 2 montre un exemple de six objets classés comme ronds."),
 F('resultat_1.png', 'Figure 2 — Capture fournie de l’interface, avec six contours affichés.', 285),
 P("Cet exemple illustre le fonctionnement de l’interface. Les six objets affichés ne suffisent pas à établir une performance statistique. La seconde capture du même résultat figure en annexe afin de conserver les éléments fournis."),
 P("La vérification visuelle est utile lorsqu’un objet est masqué, coupé par le bord ou confondu avec une ombre. Une correction manuelle devrait être enregistrée séparément du résultat automatique pour préserver la traçabilité de l’évaluation.")]),
('4.2 Étapes de traitement', [
 P("La figure 3 présente plusieurs représentations intermédiaires. Les masques inversés peuvent afficher les objets en noir sur fond blanc, alors que d’autres étapes les représentent en blanc. La polarité doit être prise en compte avant d’interpréter les régions."),
 F('seuillages.png', 'Figure 3 — Niveaux de gris, saturation et résultats de seuillage, capture fournie.', 210),
 F('comparaison.png', 'Figure 4 — Exemple local, de l’image originale aux contours retenus.', 105),
 P("La comparaison de la figure 4 permet d’identifier les pertes de contour entre le seuillage et le masque régularisé. L’exemple provient de reel_05 et ne représente pas une mesure indépendante de performance.")]),
('4.3 Masques et mesures', [
 F('masques.png', 'Figure 5 — Seuillages, gradients et masques de séparation, capture fournie.', 245),
 F('mesures.png', 'Figure 6 — Tableau des mesures affichées pour six objets, capture fournie.', 100),
 P("La figure 5 montre que les inscriptions apparaissent dans les gradients et peuvent perturber les premiers masques. La régularisation vise à obtenir des régions pleines. La figure 6 présente l’aire, le périmètre, la circularité, le rapport de forme et l’étendue de chaque objet."),
 P("Les scores affichés autour de 90,6 à 90,9 % sont des scores de classification propres à cet exemple. Leur proximité ne garantit pas que les contours ou les classes soient corrects sur d’autres images.")]),
('4.4 Neuf photos sélectionnées', [
 P("Les neuf photographies retenues pour leur comptage correct totalisent 36 objets. Le nombre prédit correspond à la référence sur chacune d’elles. La MAE est donc nulle sur cette sélection. La figure 7 compare les deux décomptes image par image."),
 F('comptage_9.png', 'Figure 7 — Comptages de référence et prédits sur les neuf images retenues.', 175),
 T(['Image', 'Réel', 'Prédit', 'Image', 'Réel', 'Prédit', 'Image', 'Réel', 'Prédit'], [['01','3','3','02','2','2','04','2','2'],['05','4','4','06','3','3','10','12','12'],['11','6','6','17','2','2','18','2','2']]),
 P("Cette sélection favorise les réussites. Le taux exact de 9/9 ne constitue pas une estimation de la fiabilité sur de nouvelles photographies. Les totaux ne démontrent pas non plus que chaque contour corresponde au bon objet ou que les formes soient correctement classées.")]),
('4.5 Évaluation externe', [
 P("Les méthodes multiseuil et séparation ont été exécutées sur les cinq images query de MEDISEG-Deploy [7]. Chaque image comporte huit boîtes de référence. Les deux méthodes ont produit les mêmes résultats pour cet essai."),
 T(['Image', 'Réel', 'Prédit', 'Erreur', 'VP', 'FP', 'FN'], [['mixed2','8','11','3','8','3','0'],['mixed3','8','11','3','3','8','5'],['mixed_redbox','8','9','1','5','4','3'],['mixed_redbox_light','8','5','3','0','5','8'],['mixed_whitebox','8','5','3','0','5','8']]),
 H('Résultats agrégés'),
 T(['Méthode','MAE','Exact','Précision','Rappel','F1'], [['Multiseuil','2,6','0/5','0,390','0,400','0,395'],['Séparation','2,6','0/5','0,390','0,400','0,395']]),
 P("Sur 40 objets de référence, 16 sont associés à une détection et 24 ne le sont pas. Les 41 prédictions comprennent 25 faux positifs. Un nombre total proche de la référence peut donc masquer de nombreuses erreurs de localisation. Les résultats ne permettent pas de départager les deux méthodes sur ce petit échantillon.")]),
('Chapitre 5 — Discussion des erreurs', [
 P("La figure 8 illustre une image externe pour laquelle aucune des cinq prédictions ne correspond à une boîte de référence au seuil d’IoU retenu. Les huit objets de référence sont manqués. Les couleurs indiquent les références non associées et les prédictions sans correspondance."),
 F('diagnostic.jpg', 'Figure 8 — Diagnostic sur mixed_redbox_light. Rouge : référence manquée. Orange : fausse détection.', 235),
 P("Dans cet exemple, certaines régions détectées se situent sur le contenant ou le fond. Le contraste du contenant et les changements d’éclairage sont des causes possibles à examiner. Le diagnostic visuel ne suffit pas à établir leur contribution respective."),
 P("Sur les cinq images externes, les erreurs de localisation sont importantes malgré un total prédit de 41 pour 40 références. Les erreurs peuvent se compenser dans le décompte. Les mesures de précision et de rappel apportent donc une information complémentaire à la MAE."),
 P("La comparaison avec les neuf photos sélectionnées doit rester descriptive. Les sources, les conditions d’acquisition et le mode de sélection diffèrent.")]),
('5.2 Limites et perspectives', [
 H('Constituer un protocole indépendant'),
 P("Collecter des photographies couvrant plusieurs fonds, distances, éclairages et densités. Annoter les boîtes et les formes de chaque objet selon un guide commun. Séparer les données par photographie source ou séance d’acquisition avant tout réglage. Réserver le test final jusqu’au gel des paramètres."),
 H('Améliorer la détection'),
 P("Étudier sur le jeu de développement les faux positifs du fond et les objets manqués. Comparer un filtrage du contenant, une normalisation de l’éclairage et des critères de forme adaptés à l’échelle. Mesurer séparément l’effet de chaque modification sur le rappel, la précision et la MAE."),
 H('Évaluer les formes'),
 P("Après association des détections aux références, construire une matrice de confusion ronde, ovale et capsule sur les objets appariés. Publier aussi les objets non détectés et les fausses détections pour éviter de surestimer la qualité globale. Examiner les erreurs entre ovale et capsule et vérifier la calibration des scores."),
 P("Un échantillon externe de cinq images fournit un premier signal de fragilité. Une évaluation plus large, diversifiée et documentée reste nécessaire avant toute conclusion sur la fiabilité en conditions réelles.")]),
('Conclusion', [
 P("Le projet a permis de mettre en place une chaîne de traitement d’images destinée au comptage et à la classification géométrique de comprimés et de capsules. Les étapes de segmentation, de mesure et de classification sont visibles dans une interface qui facilite l’examen des résultats."),
 P("Les neuf photographies sélectionnées montrent que le système peut atteindre un comptage exact sur certains cas. Le test externe sur cinq images révèle toutefois une généralisation limitée dans les conditions étudiées. La MAE de 2,6 et le score F1 de 0,395 indiquent que les améliorations doivent porter en priorité sur la localisation et la suppression des régions parasites."),
 P("La classification des formes n’a pas été validée sur les annotations externes disponibles. La prochaine étape consiste à réunir un ensemble indépendant avec des boîtes et des formes de référence, à figer les réglages avant le test et à publier les résultats par image et par classe."),
 P("Le système demeure un prototype expérimental. Une vérification humaine reste nécessaire pour interpréter les sorties, en particulier lorsque les conditions d’acquisition changent.")]),
('Bibliographie', [
 P('[1] N. Otsu, « A Threshold Selection Method from Gray-Level Histograms », IEEE Transactions on Systems, Man, and Cybernetics, 1979. https://doi.org/10.1109/TSMC.1979.4310076'),
 P('[2] J. Canny, « A Computational Approach to Edge Detection », IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986. https://doi.org/10.1109/TPAMI.1986.4767851'),
 P('[3] OpenCV, documentation des fonctions de traitement des formes. https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html'),
 P('[4] Scikit-learn, documentation des réseaux de neurones supervisés. https://scikit-learn.org/stable/modules/neural_networks_supervised.html'),
 P('[5] Streamlit, documentation de l’application. https://docs.streamlit.io/'),
 P('[6] Shape_Medicine, jeu de données diffusé sur Roboflow Universe. https://universe.roboflow.com/national-chung-cheng-university-miweg/shape_medicine'),
 P('[7] MEDISEG-Deploy, partition query, licence CC BY 4.0. https://doi.org/10.25383/city.28574786.v2'),
 P('[8] Chu, Hirani, Tarroni et Li, « Evaluating Few-Shot Pill Recognition Under Visual Domain Shift », 2026. https://arxiv.org/abs/2603.10833'),
 P('[9] Projet local, code source, résultats CSV et captures d’interface fournies par les auteurs. Les captures sont reproduites dans les figures 2, 3, 5, 6 et 9.')]),
('Annexe — Vue et reproduction', [
 F('resultat_2.png', 'Figure 9 — Seconde capture fournie du même résultat d’interface.', 220),
 H('Reproduire l’évaluation externe'),
 P('Depuis la racine du projet, avec les dépendances installées, exécuter la commande suivante.'),
 ('code', 'python tools/evaluate_mediseg.py'),
 P("Les résultats sont enregistrés dans results/mediseg_query. Les fichiers detail.csv et resume.csv contiennent les mesures. Les images de diagnostic distinguent les références manquées, les détections associées et les fausses détections."),
 P("Les images et annotations utilisées sont conservées dans data/external_mediseg_query avec leur attribution et leur licence. La commande ne calcule pas une matrice de confusion des formes, car les annotations disponibles ne donnent pas ces classes.")]),
]

# Développements méthodologiques associés aux sections correspondantes.
ADDITIONS = {
  3: [H('1.5 Critères de réussite'), P("Un système utile doit produire des résultats vérifiables à plusieurs niveaux. Le décompte renseigne sur le nombre d’objets, les boîtes permettent de contrôler leur localisation et les étiquettes décrivent les formes. Les trois résultats doivent être examinés séparément. Une photographie difficile peut conduire à une abstention ou à une vérification manuelle.")],
  4: [H('2.4 Apport des mesures'), P("Les caractéristiques géométriques constituent une représentation compacte du contour. Elles réduisent la quantité de données à traiter et rendent certaines erreurs interprétables. Elles perdent toutefois les informations de texture et de couleur. Deux objets de formes proches peuvent donc présenter des valeurs voisines malgré des différences visibles.")],
  5: [P("Les résultats de comptage sont comparés image par image. Les annotations de boîtes externes sont utilisées telles qu’elles sont fournies. Les noms des fichiers et les références sont conservés pour retrouver chaque erreur et reproduire l’analyse.")],
  6: [P("Le prétraitement ne supprime pas toutes les variations d’éclairage. Une estimation du fond peut être perturbée par de grands objets ou par des motifs étendus. La carte de contraste doit donc être interprétée comme un indice de séparation entre premier plan et fond.")],
  7: [P("Dans la méthode multiseuil, les canaux de l’espace LAB sont examinés avec plusieurs paires de seuils de Canny. Les contours proposés sont contrôlés selon leur aire, leur ajustement à une ellipse et le soutien fourni par les gradients. Une suppression des doublons évite de compter plusieurs fois des propositions très proches."), P("La variante de séparation utilise également un sélecteur appris pour examiner certaines propositions de contours. Cette étape peut remplacer une région fusionnée par plusieurs contours compatibles. Le résultat dépend à la fois des propositions disponibles et du seuil du sélecteur.")],
  8: [P("Par exemple, un rectangle de côtés 120 et 100 pixels donne un rapport de 1,2. Une perspective oblique peut modifier ce rapport pour un même comprimé. Les valeurs géométriques doivent donc être interprétées en tenant compte de la prise de vue et de la précision du contour."), P("La normalisation met les caractéristiques sur des échelles comparables avant leur entrée dans les réseaux. Le vote probabiliste combine les sorties des modèles. Une mesure de confiance élevée peut accompagner un contour incorrect, car le classificateur reçoit les mesures de ce contour.")],
  9: [P("Pour une image de référence à huit objets et une prédiction de cinq, l’erreur absolue vaut trois. Si aucune boîte ne correspond, la précision et le rappel valent zéro pour cette image. Le calcul agrégé additionne les détections sur toutes les images avant de calculer les rapports.")],
  10: [P("Les couleurs des contours sont associées aux catégories affichées. Les identifiants servent à relier chaque objet au tableau de mesures. Cette correspondance permet de retrouver une détection lorsque plusieurs objets ont une apparence similaire.")],
  11: [P("Une inscription peut introduire des bords internes qui fragmentent le masque. Les opérations de régularisation cherchent à restaurer une région cohérente. Une régularisation excessive peut également fusionner des objets ou supprimer des détails utiles à la séparation.")],
  12: [P("Les mesures sont calculées sur le contour retenu. Une erreur de segmentation modifie donc l’aire et le périmètre, puis la circularité. La comparaison des mesures avec l’image annotée aide à distinguer un problème de contour d’une ambiguïté de classification.")],
  13: [P("Le tableau regroupe les identifiants abrégés des fichiers présents dans cette sélection. Les barres de référence et de prédiction ont la même hauteur pour chaque image. Les identifiants conservent les noms des fichiers et ne représentent pas une série continue.")],
  14: [P("La somme des erreurs absolues vaut 3 + 3 + 1 + 3 + 3 = 13. La division par cinq donne une MAE de 2,6. Le rappel de 16/40 et la précision de 16/41 reflètent les associations de boîtes et fournissent une lecture différente du seul total.")],
  15: [H('5.1 Interprétation des erreurs'), P("Une fausse détection peut provenir d’une région du fond ou d’une seconde proposition pour un objet déjà détecté. Une référence manquée peut correspondre à un contour absent, fusionné ou trop éloigné de la boîte annotée. Ces catégories de causes doivent être confirmées par une inspection des images et des propositions intermédiaires.")],
  16: [P("Pour chaque modification, conserver les paramètres, la version du code et les résultats par image. Présenter les scores par condition d’acquisition lorsque le nombre d’exemples le permet. Une fois le test externe consulté pour orienter de nouveaux réglages, prévoir un autre jeu tenu à l’écart pour l’évaluation finale.")],
}
for page_number, blocks in ADDITIONS.items():
    if page_number == 15:
        PAGES[page_number-1][1].extend(blocks)
    elif page_number == 16:
        PAGES[page_number-1][1][0:0] = blocks
    else:
        PAGES[page_number-1][1].extend(blocks)

PAGES[1][1][0][1].append('Annexe complémentaire — Validation interne des formes · 21')
PAGES[1][1].append(P('Figure 10 — Matrice de confusion des formes sur la validation interne (21).'))
PAGES[8][1].append(P('Une validation interne du classificateur est présentée en annexe. Elle porte sur des caractéristiques déjà extraites et ne mesure pas les erreurs de détection.'))
PAGES.append(('Annexe — Validation interne des formes', [
 P("Un modèle a été réentraîné sur 166 exemples et évalué sur 46 exemples réservés. Le découpage regroupe les variantes portant le même nom de source avant « .rf. ». Il comprend 161 groupes d’apprentissage et 41 groupes de validation. La graine retenue est 43, après vérification de la présence des trois classes."),
 F('confusion.png', 'Figure 10 — Matrice de confusion. Lignes : formes de référence. Colonnes : formes prédites.', 190),
 P("Le modèle classe correctement 33 exemples sur 46, soit 71,7 %. Parmi les 20 capsules de référence, 13 sont reconnues comme capsules et 6 comme ovales. Les deux classes méritent une attention particulière dans les prochains essais."),
 P("Ce résultat concerne des caractéristiques extraites du jeu Shape_Medicine. Il ne représente pas la performance de bout en bout sur les photographies externes. Le découpage par nom de source limite les doublons connus sans garantir l’indépendance de toutes les scènes. Un réseau a atteint la limite d’itérations pendant l’apprentissage."),
 ('code', 'python tools/evaluate_shape_holdout.py')
]))
