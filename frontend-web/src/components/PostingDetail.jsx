import { ArrowRight, ExternalLink, MapPin } from "lucide-react";
import { prettyCompany } from "../utils";

// Shows a titled list of skills
function SkillList({ title, skills }) {
  if (!skills?.length) return null;
  return (
    <div className="posting-detail-group">
      <h3>{title}</h3>
      <div className="skill-tags">
        {skills.map((skill) => <span key={skill}>{skill}</span>)}
      </div>
    </div>
  );
}

// Shows a titled list of lines
function TextList({ title, lines }) {
  if (!lines?.length) return null;
  return (
    <div className="posting-detail-group">
      <h3>{title}</h3>
      <ul className="posting-lines">
        {lines.map((line, index) => <li key={`${line}-${index}`}>{line}</li>)}
      </ul>
    </div>
  );
}

// Shows the details of one posting
export default function PostingDetail({ posting, hasResume, onAnalyze, loading }) {
  if (loading) return <div className="panel-state">Loading posting details…</div>;
  if (!posting) return <div className="panel-state">Select a posting to see its details.</div>;

  return (
    <div className="posting-detail">
      <div className="posting-detail-header">
        <div>
          <span className="section-kicker">POSTING DETAILS</span>
          <h2>{posting.title}</h2>
          <p className="posting-company">{prettyCompany(posting.company)}</p>
          <p className="location"><MapPin size={15} /> {posting.location || "Location not listed"}</p>
        </div>
        {posting.url && (
          <a className="text-button" href={posting.url} target="_blank" rel="noopener noreferrer">
            Original posting <ExternalLink size={15} />
          </a>
        )}
      </div>

      <div className="posting-detail-actions">
        <button className="primary-button" onClick={onAnalyze} disabled={loading}>
          {hasResume ? "Analyze my resume" : "Upload resume to analyze"}
          <ArrowRight size={17} />
        </button>
        {!hasResume && <span>Upload a resume first to compare your experience with this posting.</span>}
      </div>

      <SkillList title="Required skills" skills={posting.required_skills} />
      <SkillList title="Nice to have" skills={posting.preferred_skills} />
      <TextList title="What you’ll do" lines={posting.responsibilities} />
      <TextList title="Qualifications" lines={posting.qualification_lines} />
    </div>
  );
}
