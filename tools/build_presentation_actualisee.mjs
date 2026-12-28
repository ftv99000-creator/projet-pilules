import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const runtime = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1221-1159-0_26.1221.1159.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const skill = 'C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations';
const { Presentation, PresentationFile } = await import(pathToFileURL(runtime+'/@oai/artifact-tool/dist/artifact_tool.mjs'));
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(pathToFileURL(skill+'/container_tools/native_layout_slots.mjs'));
const { applyPresentationChartFont } = await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
const root = process.cwd(), build = path.join(root,'.adapt_work'), figs=path.join(root,'rapport/figures/actualise');
const p = Presentation.create({slideSize:{width:1280,height:720}});
const C={green:'#086B3D',deep:'#064D32',ink:'#20312A',muted:'#52645A',pale:'#E8F2EB',paper:'#F5F8F5',white:'#FFFFFF',line:'#CFDDD3',blue:'#397E9F',orange:'#B86124'};
const noLine={style:'solid',fill:'none',width:0};
function rect(s,x,y,w,h,fill){return s.shapes.add({name:'Surface',geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:noLine});}
function txt(s,content,x,y,w,h,{size=22,color=C.ink,bold=false,align='left',italic=false}={}){
  const q=s.shapes.add({name:'Text',geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:noLine});
  q.text=content; q.text.style={typeface:'Arial',fontSize:`${size}pt`,color,bold,italic,alignment:align,verticalAlignment:'middle',insets:0,wrap:'square',autoFit:'none'};return q;
}
async function pic(s,file,x,y,w,h){const b=await fs.readFile(path.join(figs,file));s.images.add({blob:b,contentType:'image/png',alt:file,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function notes(s,cues,sources=[]){s.speakerNotes.text=['Notes',...cues,'','', 'Sources',...sources].join('\n');}
const master=p.masters.add('Projet');
const layout=p.layouts.add('Contenu');layout.setParentLayoutId(master.id);
const title=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:68,top:64,width:1140,height:65},style:{typeface:'Arial',fontSize:'32pt',bold:true,color:C.deep,verticalAlignment:'middle',insets:0}});
addSlideNumber(layout,{position:{left:1150,top:680,width:62,height:25},style:{typeface:'Arial',fontSize:'11pt',color:C.green,alignment:'right',verticalAlignment:'middle',insets:0}});
function body(section,heading){
 const s=p.slides.add({layoutId:layout.id});s.background.fill=C.white;
 rect(s,0,0,1280,9,C.green);txt(s,section.toUpperCase(),68,27,1050,27,{size:13,color:C.green,bold:true});
 fillLayoutSlot(s,title,heading);rect(s,68,143,1144,2,C.line);
 rect(s,68,674,1144,1,C.line);txt(s,'Vision par ordinateur',68,680,420,25,{size:11,color:C.muted});
 return s;
}
function item(s,n,head,desc,x,y,w=510){
 txt(s,n,x,y,57,45,{size:22,color:C.green,bold:true});
 txt(s,head,x+65,y,w-65,43,{size:23,color:C.deep,bold:true});
 txt(s,desc,x+65,y+45,w-65,60,{size:18,color:C.muted});
}
function row(s,label,desc,y){txt(s,label,75,y,265,40,{size:21,color:C.green,bold:true});txt(s,desc,350,y,835,40,{size:20});rect(s,75,y+48,1125,1,C.line);}
const local='Rapport académique du projet, figures et résultats locaux.';

// 1 Couverture
{
const s=p.slides.add();s.background.fill=C.paper;
rect(s,0,0,12,720,C.green);rect(s,680,0,600,720,C.pale);
await pic(s,'avant.png',680,0,600,720);
txt(s,'RAPPORT ACADÉMIQUE',70,90,580,40,{size:15,color:C.green,bold:true});
txt(s,'Détection et comptage\ndes pilules',70,173,600,150,{size:39,color:C.deep,bold:true});
txt(s,'Classification des formes par vision artificielle',70,337,555,83,{size:23,color:C.muted});
rect(s,70,470,90,4,C.green);
txt(s,'Mehdi Moussaid et Badr El Hannak',70,492,585,50,{size:22,color:C.deep,bold:true});
txt(s,'Intelligence artificielle et sciences des données',70,550,570,55,{size:16,color:C.muted});
notes(s,['Bonjour, nous sommes Mehdi Moussaid et Badr El Hannak.','Nous présentons un prototype qui compte des pilules sur une photographie et classe leur forme.'],[local]);
}
// 2 Problématique
{
const s=body('Contexte','La problématique du comptage visuel');
txt(s,'Comment compter les pilules sur une photo et reconnaître leur forme malgré les variations de fond et d’éclairage ?',75,174,1110,105,{size:27,color:C.deep,bold:true});
item(s,'01','Localiser','Délimiter chaque objet visible.',75,320,535);
item(s,'02','Compter','Calculer le nombre total d’objets.',655,320,535);
item(s,'03','Classer','Distinguer ronde, ovale et capsule.',75,455,535);
item(s,'04','Vérifier','Afficher les contours et les mesures.',655,455,535);
notes(s,['Le défi vient des ombres, des inscriptions et des objets qui se touchent.','Le système traite la forme géométrique. Il ne reconnaît ni le principe actif ni le dosage.'],[local]);
}
// 3 Architecture
{
const s=body('Méthode','Les six étapes du traitement');
const a=[['01','Image','Importer la photographie'],['02','Gradients','Appliquer plusieurs seuils'],['03','Candidats','Proposer des contours'],['04','Séparation','Diviser certains contours'],['05','Mesures','Calculer la géométrie'],['06','Classification','Attribuer une forme et compter']];
for(let i=0;i<a.length;i++){let x=75+(i%3)*385,y=185+Math.floor(i/3)*222;rect(s,x,y,350,183,C.pale);txt(s,a[i][0],x+18,y+12,65,40,{size:20,color:C.green,bold:true});txt(s,a[i][1],x+18,y+55,320,48,{size:25,color:C.deep,bold:true});txt(s,a[i][2],x+18,y+111,310,52,{size:17,color:C.muted});}
notes(s,['Présenter les étapes dans l’ordre, de gauche à droite puis en bas.','Le mode multiseuil retient des contours. Le mode séparation peut diviser certains contours fusionnés avec un sélecteur appris.'],[local,'src/counter.py','src/candidate_detection.py']);
}
// 4 Données
{
const s=body('Données','Trois sources et une validation interne');
row(s,'212 exemples','Caractéristiques de forme pour l’apprentissage Shape_Medicine',191);
row(s,'9 photos','Sélection locale de photos au comptage correct',272);
row(s,'5 images','Test externe MEDISEG-Deploy avec boîtes de référence',353);
row(s,'46 exemples','Validation interne des formes, réservée par groupe de nom source',434);
txt(s,'Les ensembles répondent à des questions différentes.',75,548,1110,55,{size:22,color:C.muted,italic:true});
notes(s,['Les 212 lignes de caractéristiques comprennent 47 rondes, 88 ovales et 77 capsules.','Les neuf photos ont été sélectionnées pour leur comptage correct. Elles ne constituent pas un test indépendant.','Les cinq images externes disposent de boîtes, mais pas de classes de forme.'],['features.csv','photos_reelles/images/reel_multi/ground_truth.csv','MEDISEG-Deploy, https://doi.org/10.25383/city.28574786.v2','results/shape_holdout/resume.json']);
}
// 5 Prétraitement
{
const s=body('Traitement','Du prétraitement aux contours');
await pic(s,'comparaison.png',70,177,1140,300);
txt(s,'Exemple local de la chaîne de traitement',75,485,1125,36,{size:17,color:C.muted,italic:true});
txt(s,'Les contours retenus sont mesurés puis classés.',75,540,1120,70,{size:24,color:C.deep,bold:true});
notes(s,['Montrer l’image originale, puis les gradients et le masque de séparation.','Les gradients répondent aussi aux inscriptions et au fond. Le sélecteur peut diviser certains contours fusionnés.','Les contours finaux sont ensuite mesurés et classés.'],[local,'rapport/figures/actualise/comparaison.png, reel_05.jpg']);
}
// 6 Segmentation
{
const s=body('Traitement','La segmentation sépare les régions');
await pic(s,'seuillages.png',70,168,735,465);
txt(s,'Canny multiseuil',840,190,365,46,{size:22,color:C.deep,bold:true});
txt(s,'Combine des gradients sur les canaux LAB.',840,237,360,68,{size:19,color:C.muted});
txt(s,'Candidats',840,327,365,46,{size:22,color:C.deep,bold:true});
txt(s,'Filtre les contours selon leur taille et leur géométrie.',840,374,360,81,{size:19,color:C.muted});
txt(s,'Séparation',840,476,365,46,{size:22,color:C.deep,bold:true});
txt(s,'Une forêt aléatoire aide à diviser certains contours fusionnés.',840,523,360,79,{size:19,color:C.muted});
notes(s,['Un masque binaire représente les régions retenues et le fond.','Le seuillage local fournit aussi des propositions auxiliaires. Les anciens seuillages ne sont plus des choix de comptage dans l’interface.','Le sélecteur enregistré utilise un seuil de 0,65. Les ellipses restent des propositions.'],[local,'src/edge_detection.py','src/candidate_detection.py']);
}
// 7 Mesures
{
const s=body('Mesures','La géométrie décrit chaque contour');
txt(s,'C = 4πA / P²',75,183,530,89,{size:38,color:C.green,bold:true});
txt(s,'Circularité proche de 1 pour un contour circulaire.',75,277,530,84,{size:21,color:C.muted});
txt(s,'Aspect = longueur / largeur',650,188,550,80,{size:28,color:C.green,bold:true});
txt(s,'Un rapport plus élevé indique une forme plus allongée.',650,277,530,84,{size:21,color:C.muted});
rect(s,75,390,1120,2,C.line);
txt(s,'Aire A',75,415,250,45,{size:22,color:C.deep,bold:true});txt(s,'Surface du contour en pixels²',75,463,500,53,{size:19});
txt(s,'Périmètre P',650,415,300,45,{size:22,color:C.deep,bold:true});txt(s,'Longueur du contour en pixels',650,463,525,53,{size:19});
txt(s,'Étendue : part du rectangle englobant occupée par le contour.',75,560,1115,50,{size:20,color:C.muted,italic:true});
notes(s,['A est l’aire et P le périmètre. La circularité est calculée à partir des deux.','Le rapport de forme utilise les côtés du rectangle orienté de surface minimale.','Une erreur de contour peut modifier toutes ces mesures.'],['src/shapes.py',local]);
}
// 8 Classification
{
const s=body('Classification','Un comité de MLP classe les formes');
item(s,'01','Entrées','Rapport de forme, circularité et étendue.',75,185,560);
item(s,'02','Normalisation','Les mesures sont mises à une échelle comparable.',75,317,560);
item(s,'03','Prédiction','Les réseaux combinent leurs scores de classe.',75,449,560);
rect(s,695,190,485,385,C.pale);
txt(s,'Classes de sortie',725,210,420,55,{size:24,color:C.deep,bold:true});
for(const [i,v] of ['Ronde','Ovale','Capsule'].entries())txt(s,v,730,285+i*78,405,58,{size:26,color:C.green,bold:true});
notes(s,['MLP signifie perceptron multicouche. Le projet combine dix petits réseaux.','Le modèle utilise trois caractéristiques géométriques normalisées.','Le score affiché est un score de classification. Il ne garantit pas la justesse du contour.'],['src/classifier.py','src/shapes.py']);
}
// 9 Interface
{
const s=body('Démonstration','Exemple de sortie sur reel_05');
await pic(s,'resultat_1.png',70,165,850,480);
txt(s,'Exemple affiché',945,210,260,45,{size:21,color:C.deep,bold:true});
txt(s,'4 objets',945,267,255,120,{size:27,color:C.green,bold:true});
txt(s,'Dans Streamlit, on peut vérifier les boîtes et corriger leur classe.',945,418,255,150,{size:19,color:C.muted});
notes(s,['Montrer l’image originale puis les quatre contours de reel_05.','Cette illustration provient de la sortie actuelle du compteur. Dans Streamlit, le total et les nombres par forme sont affichés au-dessus.','Si vous faites une démo en direct, importer une photo puis afficher les étapes et les mesures.'],[local,'rapport/figures/actualise/resultat_1.png']);
}
// 10 Résultats locaux
{
const s=body('Résultats','Neuf photos sélectionnées sont bien comptées');
txt(s,'Nombre de pilules par photo',75,162,1100,40,{size:19,color:C.muted});
const chart=s.charts.add('bar',{position:{left:75,top:215,width:790,height:390},categories:['01','02','04','05','06','10','11','17','18'],series:[{name:'Comptage correct',values:[3,2,2,4,3,12,6,2,2],fill:C.green}],hasLegend:false,dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:'15pt'}},xAxis:{textStyle:{fontSize:'15pt'}},yAxis:{textStyle:{fontSize:'13pt'},majorGridlines:{style:'solid',fill:C.line,width:1}}});
applyPresentationChartFont(chart,{fontFamily:'Arial'});
txt(s,'36 / 36',910,226,295,75,{size:33,color:C.green,bold:true});
txt(s,'Objets comptés sur cette sélection',910,309,290,82,{size:20,color:C.deep,bold:true});
txt(s,'Ces photos ont été retenues après vérification. Elles ne mesurent pas la fiabilité sur de nouvelles images.',910,410,290,155,{size:18,color:C.muted});
notes(s,['Les neuf photos totalisent 36 objets et la séparation donne les nombres de référence.','Multiseuil manque un objet sur reel_10, soit huit comptages exacts sur neuf.','La sélection a été faite après vérification. Ne pas annoncer 100 % de fiabilité générale.'],['results/rapport_actualise/comptages.csv']);
}
// Comparaison sur les cinq photos locales de test
{
const s=body('Résultats','La séparation améliore la localisation locale');
txt(s,'5 photos sélectionnées, 21 objets de référence, IoU ≥ 0,5',75,165,1120,45,{size:20,color:C.muted});
txt(s,'Méthode',75,235,300,45,{size:20,color:C.green,bold:true});
for(const [i,label] of ['MAE','Exact','VP / FP / FN','F1'].entries())txt(s,label,395+i*198,235,190,45,{size:19,color:C.green,bold:true});
rect(s,75,288,1125,2,C.line);
for(const [r,values] of [['Multiseuil','0,2','4/5','17 / 3 / 4','0,829'],['Séparation','0','5/5','19 / 2 / 2','0,905']].entries()){
 const y=305+r*90;txt(s,values[0],75,y,300,60,{size:23,color:C.deep,bold:true});
 for(let i=1;i<5;i++)txt(s,values[i],395+(i-1)*198,y,190,60,{size:23,color:C.ink});
 rect(s,75,y+70,1125,1,C.line);
}
txt(s,'Les boîtes sont approximatives et les photos ont été sélectionnées. Ce résultat reste local.',75,535,1110,70,{size:20,color:C.muted,italic:true});
notes(s,['Comparer les deux méthodes sur les cinq photos de test actives.','La séparation obtient 19 associations, deux faux positifs et deux objets manqués.','Les images sont sélectionnées pour leur comptage correct avec la séparation. Ce score ne mesure pas la généralisation.'],['data/annotations_test_400x300.csv','results/rapport_actualise/localisation.csv']);
}
// 11 Externe
{
const s=body('Résultats','Le test externe révèle des erreurs');
txt(s,'MEDISEG-Deploy, 5 images et 40 objets de référence',75,164,1100,45,{size:20,color:C.muted});
const v=[['2,6','Erreur moyenne','Objets par image'],['0,395','Score F1','Localisation à IoU ≥ 0,5'],['16 / 40','Objets associés','25 faux positifs, 24 manqués']];
for(let i=0;i<3;i++){let x=75+i*380;rect(s,x,235,350,240,C.pale);txt(s,v[i][0],x+18,252,315,72,{size:33,color:C.green,bold:true});txt(s,v[i][1],x+18,326,315,48,{size:21,color:C.deep,bold:true});txt(s,v[i][2],x+18,380,310,65,{size:17,color:C.muted});}
txt(s,'Les deux méthodes testées donnent les mêmes résultats sur ces cinq images.',75,522,1125,75,{size:21,color:C.deep,bold:true});
notes(s,['Sur cinq images externes, la MAE vaut 2,6 objets par image.','F1 combine précision et rappel. Ici, 16 détections correspondent aux références, avec 25 faux positifs et 24 objets manqués.','Les images externes ne disposent pas d’étiquettes de forme.'],['results/mediseg_query/resume.csv','MEDISEG-Deploy, https://doi.org/10.25383/city.28574786.v2']);
}
// 12 Confusion
{
const s=body('Validation des formes','La confusion concerne surtout ovale et capsule');
txt(s,'Forme prédite',290,166,485,36,{size:18,color:C.green,bold:true,align:'center'});
const labs=['Ronde','Ovale','Capsule'], mat=[[8,1,1],[0,12,4],[1,6,13]];
for(let j=0;j<3;j++)txt(s,labs[j],290+j*160,205,155,38,{size:16,color:C.deep,bold:true,align:'center'});
for(let i=0;i<3;i++){txt(s,labs[i],75,252+i*105,185,90,{size:19,color:C.deep,bold:true});for(let j=0;j<3;j++){let n=mat[i][j],x=290+j*160,y=252+i*105;rect(s,x,y,150,95,n>=8?C.green:C.pale);txt(s,String(n),x,y,150,95,{size:27,color:n>=8?C.white:C.deep,bold:true,align:'center'});}}
txt(s,'33 / 46',875,238,320,70,{size:33,color:C.green,bold:true});
txt(s,'71,7 % de formes correctes sur la validation interne.',875,315,320,115,{size:22,color:C.deep,bold:true});
txt(s,'Lignes : formes réelles. Colonnes : formes prédites.',75,595,1120,40,{size:17,color:C.muted,italic:true});
notes(s,['Lire les lignes comme les classes de référence et les colonnes comme les prédictions.','Parmi 20 capsules, 13 sont bien classées et 6 sont prédites ovales.','Cette validation porte sur des caractéristiques déjà extraites. Elle ne mesure pas la détection de bout en bout.'],['results/shape_holdout/confusion.csv','results/shape_holdout/resume.json']);
}
// 13 Limites
{
const s=body('Discussion','Les limites orientent les améliorations');
item(s,'01','Éclairage et fonds','Les reflets et les contenants créent des régions parasites.',75,183,550);
item(s,'02','Objets proches','Des contours peuvent fusionner ou manquer.',75,315,550);
item(s,'03','Formes similaires','Les ovales et capsules peuvent être confondus.',75,447,550);
rect(s,675,188,2,390,C.line);
txt(s,'Prochaines étapes',710,194,475,55,{size:24,color:C.deep,bold:true});
txt(s,'Collecter des images variées avec des boîtes et des formes annotées.',710,267,470,95,{size:21});
txt(s,'Ajuster les méthodes sur un jeu de développement, puis tester sur un jeu indépendant.',710,397,470,130,{size:21});
notes(s,['Les erreurs de segmentation peuvent entraîner un mauvais comptage et une mauvaise classification.','Nous proposons de diversifier les photos et de séparer les données avant le réglage.','La vérification humaine reste nécessaire pour les cas difficiles.'],[local,'results/mediseg_query/detail.csv']);
}
// 14 Conclusion
{
const s=body('Conclusion','Un prototype à améliorer sur les cas difficiles');
txt(s,'Le système localise les objets, mesure leur forme et affiche un décompte vérifiable.',75,193,1090,125,{size:29,color:C.deep,bold:true});
rect(s,75,350,1120,2,C.line);
txt(s,'À retenir',75,378,270,48,{size:22,color:C.green,bold:true});
txt(s,'Les résultats sélectionnés sont corrects. Le test externe montre que la généralisation doit être améliorée.',75,431,1090,93,{size:23});
txt(s,'Merci pour votre attention',75,555,1100,60,{size:26,color:C.green,bold:true});
notes(s,['Résumer le fonctionnement et rappeler la limite principale.','Le système classe des formes. Il ne détermine pas la composition ou le dosage d’un médicament.','Merci pour votre attention. Nous sommes prêts à répondre à vos questions.'],[local]);
}

await fs.mkdir(build,{recursive:true});
const out=await PresentationFile.exportPptx(p);await out.save(path.join(build,'candidate.pptx'));
if(process.env.RENDER==='1'){
 const dir=path.join(build,'renders');await fs.mkdir(dir,{recursive:true});
 for(const [i,s] of p.slides.items.entries()){
  const png=await p.export({slide:s,format:'png',scale:0.75});
  await fs.writeFile(path.join(dir,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 }
}
console.log(`Exporté ${p.slides.items.length} diapositives`);
