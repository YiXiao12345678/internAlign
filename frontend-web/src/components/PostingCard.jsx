import { ChevronRight } from "lucide-react";
import { logoColor, prettyCompany } from "../utils";

// Card for one posting
export default function PostingCard({ posting, selected, onSelect }) {
  const company = prettyCompany(posting.company);
  const skillCount = posting.required_skills?.length || 0;

  return (
    <article className={`job-card posting-card ${selected ? "selected" : ""}`}>
      <div className="job-card-top">
        <div className={`company-logo ${logoColor(posting.company)}`}>{company.charAt(0)}</div>
        <span className="posting-type">Internship</span>
      </div>

      <span className="company-name">{company}</span>
      <h3>{posting.title}</h3>
      <p className="location">{posting.location || "Location not listed"}</p>
      <p className="posting-skills">
        {skillCount ? `${skillCount} required skill${skillCount === 1 ? "" : "s"}` : "Skills not listed"}
      </p>

      <button className="view-job" onClick={() => onSelect(posting.id)}>
        View posting <ChevronRight size={16} />
      </button>
    </article>
  );
}
