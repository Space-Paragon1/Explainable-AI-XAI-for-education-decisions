import type { Feature, Language } from "../types";

// The page's own words in three languages. What is said about the student comes from the
// server, where every sentence is checked against the facts (xai_ed.narrative).

interface Words {
  language: string;
  title: string;
  steps: string;
  what: string;
  send: string;
  sending: string;
  empty: string;
  answer: string;
  later: string;
  soon: string;
  sent: string;
  sentText: string;
  seeSent: string;
  answered: string;
  readAnswer: string;
  told: string;
  sentOn: (day: string) => string;
  add: string;
  writeBack: string;
  based: string;
  basedText: string;
  pdf: string;
  preparing: string;
  out: string;
  loading: string;
  failed: string;
  again: string;
  back: string;
  simulated: string;
  from: string;
  to: string;
  missing: string;
  record: Partial<Record<Feature, (v: number) => string>>;
}

const share = (v: number) => `${(100 * v).toFixed(0)}%`;
const part = (v: number) => `${(100 * v).toFixed(0)}\u00a0%`; // French
const whole = (v: number) => v.toFixed(0);
const one = (v: number, single: string, many: string) => `${whole(v)} ${whole(v) === "1" ? single : many}`;

export const WORDS: Record<Language, Words> = {
  en: {
    language: "Language",
    title: "How your course is going",
    steps: "Your next steps",
    what: "What does not fit?",
    send: "Send to my advisor",
    sending: "Sending…",
    empty: "Write a few words first.",
    answer: "Your advisor's answer",
    later: "It will appear here after you send your message.",
    soon: "It will appear here as soon as it arrives.",
    sent: "Your message is with your advisor.",
    sentText: "You do not need to do anything else now.",
    seeSent: "See what you sent",
    answered: "Your advisor has answered you.",
    readAnswer: "Read the answer",
    told: "What you told us",
    sentOn: (day) => `Sent ${day}`,
    add: "Add something to my message",
    writeBack: "Write back",
    based: "See what this is based on",
    basedText:
      "Your course records so far, compared with those of earlier students. Your name, gender and background are not used. If a record is wrong, please tell us above.",
    pdf: "Save as PDF",
    preparing: "Preparing…",
    out: "Sign out",
    loading: "Loading your page",
    failed: "Your page did not load",
    again: "Try again",
    back: "Back to the advisor's page",
    simulated: "Simulated student, not a real person",
    from: "From",
    to: "to",
    missing: "not recorded",
    record: {
      study_time_min: (v) => `Study time: ${whole(v)} minutes a week`,
      practice_completion_rate: (v) => `Practice completed: ${share(v)}`,
      avg_quiz_score: (v) => `Average quiz result: ${whole(v)} out of 100`,
      quiz_attempts: (v) => `Practice quizzes taken: ${whole(v)}`,
      hint_usage_rate: (v) => `Use of hints: ${share(v)}`,
      attendance_rate: (v) => `Attendance: ${share(v)}`,
      days_since_last_activity: (v) => `Last active: ${one(v, "day", "days")} ago`,
      prereq_mastery: (v) => `Grasp of the earlier topics: ${share(v)}`,
    },
  },
  es: {
    language: "Idioma",
    title: "Cómo va tu curso",
    steps: "Tus próximos pasos",
    what: "¿Qué no encaja?",
    send: "Enviar a la persona que me orienta",
    sending: "Enviando…",
    empty: "Escribe primero unas palabras.",
    answer: "La respuesta de quien te orienta",
    later: "Aparecerá aquí después de que envíes tu mensaje.",
    soon: "Aparecerá aquí en cuanto llegue.",
    sent: "La persona que te orienta ya tiene tu mensaje.",
    sentText: "Por ahora no tienes que hacer nada más.",
    seeSent: "Ver lo que enviaste",
    answered: "La persona que te orienta te ha respondido.",
    readAnswer: "Leer la respuesta",
    told: "Lo que nos contaste",
    sentOn: (day) => `Enviado el ${day}`,
    add: "Añadir algo a mi mensaje",
    writeBack: "Responder",
    based: "Ver en qué se basa",
    basedText:
      "En tus registros del curso hasta ahora, comparados con los de estudiantes anteriores. No se usan tu nombre, tu género ni tu origen. Si un registro es incorrecto, dínoslo arriba.",
    pdf: "Guardar como PDF",
    preparing: "Preparando…",
    out: "Cerrar sesión",
    loading: "Cargando tu página",
    failed: "Tu página no se ha cargado",
    again: "Intentar de nuevo",
    back: "Volver a la página de orientación",
    simulated: "Estudiante simulado, no es una persona real",
    from: "De",
    to: "a",
    missing: "sin registro",
    record: {
      study_time_min: (v) => `Tiempo de estudio: ${whole(v)} minutos por semana`,
      practice_completion_rate: (v) => `Práctica completada: ${share(v)}`,
      avg_quiz_score: (v) => `Resultado medio en los cuestionarios: ${whole(v)} de 100`,
      quiz_attempts: (v) => `Cuestionarios de práctica hechos: ${whole(v)}`,
      hint_usage_rate: (v) => `Uso de pistas: ${share(v)}`,
      attendance_rate: (v) => `Asistencia: ${share(v)}`,
      days_since_last_activity: (v) => `Última actividad: hace ${one(v, "día", "días")}`,
      prereq_mastery: (v) => `Dominio de los temas previos: ${share(v)}`,
    },
  },
  fr: {
    language: "Langue",
    title: "Où en est votre cours",
    steps: "Vos prochaines étapes",
    what: "Qu’est-ce qui ne correspond pas ?",
    send: "Envoyer à mon conseiller ou ma conseillère",
    sending: "Envoi…",
    empty: "Écrivez d’abord quelques mots.",
    answer: "La réponse de votre conseiller ou conseillère",
    later: "Elle apparaîtra ici après l’envoi de votre message.",
    soon: "Elle apparaîtra ici dès son arrivée.",
    sent: "Votre message est bien arrivé.",
    sentText: "Vous n’avez rien d’autre à faire pour l’instant.",
    seeSent: "Voir ce que vous avez envoyé",
    answered: "Vous avez reçu une réponse.",
    readAnswer: "Lire la réponse",
    told: "Ce que vous nous avez dit",
    sentOn: (day) => `Envoyé le ${day}`,
    add: "Compléter mon message",
    writeBack: "Répondre",
    based: "Voir sur quoi cela repose",
    basedText:
      "Sur vos données de cours jusqu’ici, comparées à celles d’étudiants précédents. Votre nom, votre genre et votre origine ne sont pas utilisés. Si une donnée est fausse, dites-le-nous plus haut.",
    pdf: "Enregistrer en PDF",
    preparing: "Préparation…",
    out: "Se déconnecter",
    loading: "Chargement de votre page",
    failed: "Votre page ne s’est pas chargée",
    again: "Réessayer",
    back: "Retour à la page du conseiller",
    simulated: "Étudiant simulé, pas une personne réelle",
    from: "De",
    to: "à",
    missing: "non enregistré",
    record: {
      study_time_min: (v) => `Temps d’étude : ${whole(v)} minutes par semaine`,
      practice_completion_rate: (v) => `Entraînement terminé : ${part(v)}`,
      avg_quiz_score: (v) => `Résultat moyen aux quiz : ${whole(v)} sur 100`,
      quiz_attempts: (v) => `Quiz d’entraînement faits : ${whole(v)}`,
      hint_usage_rate: (v) => `Recours aux indices : ${part(v)}`,
      attendance_rate: (v) => `Assiduité : ${part(v)}`,
      days_since_last_activity: (v) => `Dernière activité : il y a ${one(v, "jour", "jours")}`,
      prereq_mastery: (v) => `Maîtrise des notions préalables : ${part(v)}`,
    },
  },
};

const SHARES: Feature[] = ["hint_usage_rate", "attendance_rate", "practice_completion_rate", "prereq_mastery"];
/** The large numbers of a step: "126" and "235 min", "65%" and "39%". */
export function ends(f: Feature | undefined, a: number, b: number, language: Language) {
  if (f && SHARES.includes(f)) {
    const text = language === "fr" ? part : share;
    return [text(a), text(b)];
  }
  return [whole(a), f === "study_time_min" ? `${whole(b)} min` : whole(b)];
}

const KEPT = "xai-ed-language";
export function firstLanguage(): Language {
  const kept = localStorage.getItem(KEPT) ?? navigator.language.slice(0, 2);
  return kept === "es" || kept === "fr" ? kept : "en";
}
export function keepLanguage(language: Language): void {
  localStorage.setItem(KEPT, language);
}
