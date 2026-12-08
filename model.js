/* =====================================================================
   model.js — Modèle de classification k-NN (k plus proches voisins)
   Smart Diagnostic — BUT Mesures Physiques
   ---------------------------------------------------------------------
   Rôle : à partir des signatures acoustiques enregistrées (jeu train),
   prédire l'état d'un nouveau son :
     0 = Arrêt / fond sonore, 1 = Régime A, 2 = Régime B,
    -1 = Indéterminé (rejet).
   Aucune bibliothèque, aucune API externe : tout est calculé localement.
   ===================================================================== */

const NB_CLASSES = 3;

/**
 * Distance euclidienne entre deux signatures.
 * d(a,b) = racine( somme_i (a_i - b_i)^2 )
 * Exemple : a = (0.2 ; 0.5), b = (0.5 ; 0.9) -> d = racine(0.09 + 0.16) = 0.5
 * @param {number[]} a  signature 1 (10 valeurs normalisées entre 0 et 1)
 * @param {number[]} b  signature 2 (même longueur)
 * @returns {number} distance >= 0
 */
function distance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) {
    throw new Error("distance : a et b doivent être des tableaux de nombres");
  }
  if (a.length !== b.length) {
    throw new Error("distance : vecteurs de tailles différentes (" + a.length + " et " + b.length + ")");
  }
  let somme = 0;
  for (let i = 0; i < a.length; i++) {
    const ecart = a[i] - b[i];
    somme += ecart * ecart;
  }
  return Math.sqrt(somme);
}

/**
 * Classification k-NN avec règle de rejet.
 * Étapes :
 *  1. calcul de la distance entre v et chaque exemple d'apprentissage ;
 *  2. tri par distance croissante ;
 *  3. sélection des k plus proches voisins ;
 *  4. vote : votes[c] = nombre de voisins de la classe c ;
 *  5. décision : classe ayant une majorité stricte (votes > k/2) ;
 *  6. rejet (label = -1) si aucune majorité stricte
 *     OU si le voisin le plus proche est trop loin (d > maxDistance).
 * @param {{label:number, v:number[]}[]} samples  exemples étiquetés (train)
 * @param {number[]} v            signature à classer
 * @param {number} k              nombre de voisins
 * @param {number} maxDistance    seuil de rejet
 * @returns {{label:number, votes:number[], d:number}}
 */
function classify(samples, v, k, maxDistance) {
  if (!Array.isArray(samples)) {
    throw new Error("classify : samples doit être un tableau");
  }
  if (!Number.isInteger(k) || k < 1) {
    throw new Error("classify : k doit être un entier >= 1");
  }
  if (samples.length < k) {
    throw new Error("classify : pas assez d'exemples (" + samples.length + ") pour k = " + k);
  }

  // 1. Distances à tous les exemples (on ne modifie pas le tableau d'origine)
  const voisins = samples.map(function (s) {
    return { label: s.label, d: distance(s.v, v) };
  });

  // 2. Tri par distance croissante
  voisins.sort(function (x, y) { return x.d - y.d; });

  // 3. et 4. Vote des k plus proches voisins
  const votes = new Array(NB_CLASSES).fill(0);
  for (let i = 0; i < k; i++) {
    const lab = voisins[i].label;
    if (Number.isInteger(lab) && lab >= 0 && lab < NB_CLASSES) {
      votes[lab]++;
    }
  }

  // Distance au plus proche voisin (sert à la règle de rejet)
  const d = voisins[0].d;

  // 5. Majorité stricte : strictement plus de la moitié des k votes
  let label = -1;
  for (let c = 0; c < NB_CLASSES; c++) {
    if (votes[c] * 2 > k) {
      label = c;
      break;
    }
  }

  // 6. Rejet si le son est trop éloigné de tout ce qui a été appris
  if (typeof maxDistance === "number" && d > maxDistance) {
    label = -1;
  }

  return { label: label, votes: votes, d: d };
}

// Export pour les tests sous Node.js (sans effet dans le navigateur)
if (typeof module !== "undefined" && module.exports) {
  module.exports = { distance, classify };
}
