// Returns a greeting for the time of day
export function greeting(date = new Date()) {
  const hour = date.getHours();
  if (hour < 5) return "Good evening";
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

// Formats today's date
export function today(date = new Date()) {
  return date.toLocaleDateString(undefined, {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
  });
}

// Returns the initials of a name
export function initials(name = "") {
  return (
    name
      .split(" ")
      .filter(Boolean)
      .map((part) => part[0])
      .join("")
      .slice(0, 2)
      .toUpperCase() || "U"
  );
}

const LOGO_COLORS = ["purple", "blue", "orange"];
// Picks a stable logo color for a name
export function logoColor(name = "") {
  let hash = 0;
  for (const char of name) hash = (hash * 31 + char.charCodeAt(0)) % 997;
  return LOGO_COLORS[hash % LOGO_COLORS.length];
}

// Turns a company slug into a readable name
export function prettyCompany(slug = "") {
  return slug
    .replace(/[-_]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
}

export const STATUS = {
  Supported: { tone: "matched", icon: "✓", label: "Supported" },
  "Partially supported": { tone: "partial", icon: "!", label: "Partial" },
  "Not found": { tone: "missing", icon: "×", label: "Missing" },
};

// Maps a score to a style band
export function scoreBand(score) {
  if (score == null) return "none";
  if (score >= 70) return "strong";
  if (score >= 50) return "partial";
  return "stretch";
}

// Formats an API timestamp as a date
export function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}
