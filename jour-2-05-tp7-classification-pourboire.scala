// =====================================================================================================
//  JOUR 2 - 05 - TP 7 : CE CLIENT LAISSERA-T-IL UN POURBOIRE ? (CLASSIFICATION)
//  Formation Spark 4 & Machine Learning (Scala)
//  Source : support du jour 2, slides 39 et 42 à 46 (TP 7, 50 minutes)
// =====================================================================================================
//
//  LA QUESTION MÉTIER
//  « Ce client laissera-t-il un pourboire ? »  La réponse est OUI ou NON : pas un nombre, une CASE.
//  Ranger dans une case s'appelle une CLASSIFICATION.
//  Image : un filtre anti-spam décide « indésirable » ou « pas indésirable ».
//
//  LES DEUX MODÈLES COMPARÉS
//    Random Forest (forêt aléatoire) : « la sagesse des foules ». 50 arbres de décision apprennent
//        chacun sur un échantillon différent, puis VOTENT. Les erreurs des uns sont compensées
//        par les autres. Donne aussi une probabilité (« 72 % de chances de pourboire »).
//    LinearSVC (SVM linéaire) : cherche la meilleure FRONTIÈRE droite entre les « oui » et les « non »,
//        celle qui laisse la plus grande marge de chaque côté.
//
//  COMMENT NOTER UN CLASSIFIEUR
//    Matrice de confusion : un tableau 2 x 2 qui compte les bonnes et les mauvaises réponses.
//    Précision : quand le modèle dit « pourboire », a-t-il raison ?
//    Rappel    : parmi les vrais pourboires, combien en a-t-il trouvé ?
//    AUC       : une note globale entre 0,5 (pile ou face) et 1 (parfait).
//
//  NOTE SUR LE SUPPORT
//  La slide 39 montre  BinaryClassificationEvaluator(metricName='areaUnderROC') : c'est l'écriture Python.
//  En Scala :  new BinaryClassificationEvaluator().setMetricName("areaUnderROC")  (étape 3 ci-dessous).
//
//  CRITÈRE DE RÉUSSITE : AUC supérieure à 0,65 et courbe ROC tracée.
//
//  COMMENT LANCER CE FICHIER
//      :load jour2/jour-2-code-scala/jour-2-05-tp7-classification-pourboire.scala
//  ou copier-coller les blocs un par un après  scala> .
//  DURÉE : l'étape 5 (courbe ROC) prend 1 à 2 minutes ; le bonus, plusieurs minutes.
// =====================================================================================================


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 0 - Vérification et outils
// -----------------------------------------------------------------------------------------------------
// doit afficher : true
new java.io.File("data/trips.parquet").exists

// l'outil de graphiques, pour la courbe ROC.   doit afficher : object Viz
:load scripts/Viz.scala

import org.apache.spark.sql.functions._
import org.apache.spark.ml.Pipeline
// VectorAssembler : rassemble les features dans une colonne ; StandardScaler : les met à la même échelle
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
// les deux classifieurs
import org.apache.spark.ml.classification.{RandomForestClassifier, LinearSVC}
// l'outil qui calcule l'AUC
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
// une fonction pour « ouvrir » la colonne de probabilités (étape 5)
import org.apache.spark.ml.functions.vector_to_array


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 1 - Les données et la réponse à prédire
// -----------------------------------------------------------------------------------------------------
val zones = spark.read.option("header", "true").option("inferSchema", "true").csv("data/taxi_zone_lookup.csv")

val df = (spark.read.parquet("data/trips.parquet")
  // payment_type = 1 : paiement par CARTE uniquement.
  // Pourquoi ? En espèces, le pourboire n'est pas enregistré : il vaut toujours 0 dans les données.
  // Si on gardait les espèces, le modèle apprendrait « espèces => pas de pourboire » : une fausse règle.
  .filter("trip_distance > 0 AND payment_type = 1")
  .withColumn("heure", hour(col("tpep_pickup_datetime")))
  .join(zones.select(col("LocationID").as("PULocationID"), col("Borough")), "PULocationID")
  // LE LABEL : la réponse à prédire.  (tip_amount > 0) vaut vrai ou faux ; cast("double") en fait 1.0 ou 0.0.
  // 1.0 = pourboire, 0.0 = pas de pourboire. Les modèles veulent des nombres, pas des vrai / faux.
  .withColumn("label", (col("tip_amount") > 0).cast("double"))
  // Deux features FABRIQUÉES À LA MAIN à partir de ce que l'on sait du métier :
  //   manhattan : 1.0 si la course part de Manhattan, 0.0 sinon      (=== est le « égal » des colonnes)
  .withColumn("manhattan", (col("Borough") === "Manhattan").cast("double"))
  //   nuit : 1.0 si la course part entre 20 h et 5 h, 0.0 sinon      (|| veut dire « ou »)
  .withColumn("nuit", (col("heure") >= 20 || col("heure") < 5).cast("double")))

// Quelle proportion de courses a un pourboire ?  La moyenne d'une colonne de 0 et de 1 donne ce taux.
// doit afficher : Taux de pourboire : 52.4 %
// LECTURE : à peu près une course sur deux. Les deux classes sont équilibrées : l'AUC sera fiable.
println(f"Taux de pourboire : ${df.agg(avg("label")).first().getDouble(0) * 100}%.1f %%")

// 80 % pour apprendre, 20 % pour noter. La graine est 7 ici (peu importe la valeur, tant qu'elle est fixée).
val Array(train, test) = df.randomSplit(Array(0.8, 0.2), seed = 7)


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 2 - Deux pipelines : les mêmes features, deux modèles
// -----------------------------------------------------------------------------------------------------
// Poste 1 : rassembler les 5 features dans une colonne « features_brutes »
val assembleur = new VectorAssembler().setInputCols(Array("trip_distance", "heure", "passenger_count", "manhattan", "nuit")).setOutputCol("features_brutes")

// Poste 2 : mettre toutes les features à la même échelle.
// Sans cela, une distance (0 à 30) pèserait plus qu'un indicateur 0 / 1, simplement parce que
// ses nombres sont plus grands. C'est indispensable pour le SVM.
val scaler = new StandardScaler().setInputCol("features_brutes").setOutputCol("features")

// Pipeline A : la forêt aléatoire.
//   setNumTrees(50) : 50 arbres ;  setMaxDepth(6) : 6 questions au plus par arbre ;
//   setSeed(1) : fixe le hasard, pour retrouver les chiffres du support.
val rf = new Pipeline().setStages(Array(assembleur, scaler, new RandomForestClassifier().setNumTrees(50).setMaxDepth(6).setSeed(1))).fit(train)

// Pipeline B : le SVM linéaire.  setMaxIter(50) : 50 passes d'ajustement au plus.
// Le message « ERROR OWLQN: Failure! Resetting history » qui peut apparaître vient de
// l'optimiseur interne : il est sans conséquence.
val svm = new Pipeline().setStages(Array(assembleur, scaler, new LinearSVC().setMaxIter(50))).fit(train)


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 3 - L'AUC des deux modèles
// -----------------------------------------------------------------------------------------------------
// AUC = aire sous la courbe ROC.  0,5 = le modèle répond au hasard ; 1 = il ne se trompe jamais.
val auc = new BinaryClassificationEvaluator().setMetricName("areaUnderROC")

// Les prédictions de la forêt sur le test. Colonnes ajoutées : prediction (0 ou 1) et probability.
val pred = rf.transform(test)

// doit afficher : AUC Random Forest : 0.696   AUC LinearSVC : 0.699
// LECTURE : 0,70 = nettement mieux que le hasard, sans être excellent.
// Le pourboire reste un comportement humain : la distance et l'heure n'expliquent pas tout.
println(f"AUC Random Forest : ${auc.evaluate(pred)}%.3f   AUC LinearSVC : ${auc.evaluate(svm.transform(test))}%.3f")


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 4 - La matrice de confusion, puis la précision et le rappel
// -----------------------------------------------------------------------------------------------------
// Un tableau croisé : en lignes la VRAIE réponse (label), en colonnes la réponse du MODÈLE (prediction).
//   pivot("prediction") transforme les valeurs de prediction (0.0, 1.0) en colonnes.
// doit afficher :
//   label 0.0 -> 6060 prédits 0, 2481 prédits 1
//   label 1.0 -> 4188 prédits 0, 5234 prédits 1
//
//                         prédit : rien          prédit : pourboire
//   réel : rien           6060 vrais négatifs    2481 faux positifs
//   réel : pourboire      4188 faux négatifs     5234 vrais positifs
//
// LECTURE : sur les 9422 vrais pourboires du test, le modèle en trouve 5234 et en rate 4188.
pred.groupBy("label").pivot("prediction").count().orderBy("label").show()

// vp = vrais positifs : le modèle a dit « pourboire » et il y en a eu un.   (.toDouble pour diviser avec des décimales)
val vp = pred.filter("label = 1 AND prediction = 1").count().toDouble
// fp = faux positifs : le modèle a dit « pourboire », à tort.
val fp = pred.filter("label = 0 AND prediction = 1").count()
// fn = faux négatifs : il y avait un pourboire, le modèle ne l'a pas vu.
val fn = pred.filter("label = 1 AND prediction = 0").count()

// Précision = vp / (vp + fp) : quand le modèle annonce un pourboire, il a raison 68 fois sur 100.
// Rappel    = vp / (vp + fn) : il repère 56 % des vrais pourboires.
// doit afficher : Précision = 0.678   Rappel = 0.556
//
// LAQUELLE PRIVILÉGIER ? Celle qui reflète le coût des erreurs :
//   - un rappel « pensez au pourboire » envoyé à tort ne coûte presque rien -> viser le rappel ;
//   - une prime versée au chauffeur sur une prédiction fausse coûte cher     -> viser la précision.
println(f"Précision = ${vp / (vp + fp)}%.3f   Rappel = ${vp / (vp + fn)}%.3f")


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 5 - La courbe ROC
// -----------------------------------------------------------------------------------------------------
// Le modèle ne répond pas vraiment « oui » ou « non » : il donne une PROBABILITÉ, puis on applique
// un SEUIL (0,5 par défaut : au-dessus, « oui »). En baissant le seuil, on trouve plus de pourboires
// (meilleur rappel) mais on se trompe plus souvent. La courbe ROC montre ce compromis pour TOUS les seuils.
//
// La colonne « probability » contient deux nombres : [proba de 0, proba de 1].
// vector_to_array(…)(1) prend le second : la probabilité de la classe 1, « pourboire ». On l'appelle p.
val scores = pred.select(col("label"), vector_to_array(col("probability"))(1).as("p"))

// 51 seuils bien répartis : les quantiles de p (0 %, 2 %, 4 % … 100 %), plus 1.01 pour le point de départ.
//   (0 to 50).map(_ / 50.0)  ->  0.0, 0.02, 0.04 … 1.0
val seuils = scores.stat.approxQuantile("p", (0 to 50).map(_ / 50.0).toArray, 0.001) :+ 1.01

// Le nombre total de vrais « oui » et de vrais « non » dans le test.
val positifs = scores.filter("label = 1").count().toDouble
val negatifs = scores.filter("label = 0").count().toDouble

// Pour chaque seuil s, un point de la courbe :
//   horizontal (fpr) = part des « non » classés « oui » à tort      -> le taux de faux positifs
//   vertical   (tpr) = part des « oui » correctement retrouvés       -> le taux de vrais positifs (le rappel)
// Cette ligne lance une centaine de petits calculs : comptez 1 à 2 minutes.
val roc = seuils.map { s => (scores.filter(col("p") >= s && col("label") === 0).count() / negatifs, scores.filter(col("p") >= s && col("label") === 1).count() / positifs) }

// On transforme la liste de points en DataFrame, puis on la dessine.
val rocDf = spark.createDataFrame(roc.toSeq).toDF("fpr", "tpr")

// doit afficher : Graphique écrit : …\jour2\out\tp7\roc.html      (à ouvrir dans le navigateur : dossier jour2\out\tp7)
// COMMENT LIRE LA COURBE : plus elle monte vite vers le coin en haut à gauche, meilleur est le modèle.
// La diagonale correspond au hasard (AUC = 0,5).
Viz.scatter(rocDf, "fpr", "tpr", f"Courbe ROC – pourboire (AUC = ${auc.evaluate(pred)}%.2f)", "jour2/out/tp7/roc.html", mode = "lines+markers")


// -----------------------------------------------------------------------------------------------------
// ÉTAPE 6 - Sauvegarder le Random Forest
// -----------------------------------------------------------------------------------------------------
// Le TP 11 de demain (streaming) rechargera ce modèle.
// ATTENTION : le TP 11 du dépôt le cherche dans  out/modele_pourboire , à la racine du dépôt.
// Ici il est rangé dans  jour2/out/modele_pourboire  : au TP 11, donner ce chemin-ci à PipelineModel.load.
// On garde la forêt même si le SVM a une AUC un peu meilleure : demain, il faudra une PROBABILITÉ,
// et LinearSVC n'en fournit pas.
rf.write.overwrite().save("jour2/out/modele_pourboire")


// -----------------------------------------------------------------------------------------------------
// BONUS - Chercher les meilleurs réglages par validation croisée
// -----------------------------------------------------------------------------------------------------
// Combien d'arbres ? Quelle profondeur ? Plutôt que de deviner, on essaie plusieurs combinaisons.
// ATTENTION : 12 entraînements, plusieurs minutes.
import org.apache.spark.ml.tuning.{CrossValidator, ParamGridBuilder}

val rfc = new RandomForestClassifier().setSeed(1)

// La grille des essais : 2 valeurs pour le nombre d'arbres x 2 valeurs pour la profondeur = 4 combinaisons.
val grille = new ParamGridBuilder().addGrid(rfc.numTrees, Array(20, 50)).addGrid(rfc.maxDepth, Array(5, 8)).build()

// La validation croisée : le train est coupé en 3 parts (setNumFolds(3)). Chaque combinaison est
// entraînée 3 fois, chaque fois sur 2 parts et notée sur la 3e. On garde la meilleure moyenne.
// Le test n'est PAS utilisé ici : il reste réservé à la note finale.
//   setEvaluator(auc)    : la note utilisée pour comparer
//   setParallelism(2)    : 2 entraînements en même temps
val cv = new CrossValidator().setEstimator(new Pipeline().setStages(Array(assembleur, scaler, rfc))).setEstimatorParamMaps(grille).setEvaluator(auc).setNumFolds(3).setParallelism(2)

val meilleur = cv.fit(train)

// On va chercher, dans le meilleur pipeline, son dernier poste (la forêt) pour lire ses réglages.
// asInstanceOf[…] dit à Scala : « je sais que cet objet est de ce type précis ».
val best = meilleur.bestModel.asInstanceOf[org.apache.spark.ml.PipelineModel].stages.last.asInstanceOf[org.apache.spark.ml.classification.RandomForestClassificationModel]

// doit afficher : Meilleur : numTrees=50, maxDepth=8 — AUC test = 0.699
// LECTURE : 0,696 -> 0,699. Presque rien. Les réglages ne remplacent pas de meilleures features.
println(f"Meilleur : numTrees=${best.getNumTrees}, maxDepth=${best.getMaxDepth} — AUC test = ${auc.evaluate(meilleur.transform(test))}%.3f")


// =====================================================================================================
//  SUITE  ->  jour-2-06-tp8-clustering-kmeans.scala
//  Pour quitter spark-shell :   :quit
// =====================================================================================================
