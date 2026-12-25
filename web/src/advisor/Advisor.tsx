import { type Frame, Top } from "../App";
import { useApi } from "../api";
import { to } from "../route";
import type { Contest } from "../types";
import { Button, useSession } from "../ui";
import { AllStudents } from "./AllStudents";
import { Caseload } from "./Caseload";
import { ClassList } from "./ClassList";
import { Objections } from "./Objections";
import { StudentFull } from "./StudentFull";

export default function Advisor({
  page,
  rest,
  tools,
  setExact,
}: Frame & { setExact: (exact: boolean) => void }) {
  const { exact, me } = useSession();
  const contests = useApi<Contest[]>("/contests");
  const open = contests.data?.filter((c) => !c.answer) ?? [];
  const full = page === "students" && rest[0];
  return (
    <div className={page === "caseload" ? "app day-view" : "app"}>
      <Top
        nav={[
          ["Caseload", "caseload"],
          [`Objections to answer${contests.data ? ` (${open.length})` : ""}`, "objections"],
        ]}
        at={page === "students" ? "caseload" : page}
      >
        <button
          type="button"
          className="switch"
          role="switch"
          aria-checked={exact}
          onClick={() => setExact(!exact)}
        >
          Exact numbers
          <span />
        </button>
        {page !== "class-list" && !me.demo && (
          <Button
            kind="quiet"
            icon="upload"
            onClick={() => {
              window.location.hash = to("class-list");
            }}
          >
            Upload class list (CSV)
          </Button>
        )}
        {tools}
      </Top>
      {page === "caseload" && <Caseload chosen={rest[0]} />}
      {full && <StudentFull key={full} id={full} />}
      {page === "students" && !full && <AllStudents />}
      {page === "objections" && <Objections on={contests} chosen={rest[0]} />}
      {page === "class-list" && <ClassList />}
    </div>
  );
}
