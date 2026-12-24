// Drawn on a 24 × 24 grid, in the colour of the text beside them. Always next to words, so
// screen readers skip them.
const PATHS = {
  info: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18M12 11v5M12 8v.01",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v4h16v-4",
  back: "M20 12H4M10 6l-6 6 6 6",
  pdf: "M14 3H6v18h12V7zM14 3v4h4M12 11v6M9 14l3 3 3-3",
  device_loan: "M5 5h14v10H5zM2.5 19h19",
  tutoring:
    "M8 5a3 3 0 1 0 0 6a3 3 0 0 0 0-6M17 6.5a2.5 2.5 0 1 0 0 5a2.5 2.5 0 0 0 0-5M2.5 20c0-4 2.5-6 5.5-6s5.5 2 5.5 6M16 14.500c3 0 5 1.800 5 5",
  flexible_schedule: "M4 6h16v14H4zM4 10h16M8 3v4M16 3v4M9 15h6",
  warning: "M12 4L2.5 20h19zM12 10v5M12 17.5v.01",
  check: "M5 13l5 5 9-11",
  rising: "M3 17l6-6 4 4 8-9M15 6h6v6",
  save: "M12 4v11M7 11l5 5 5-5M4 20h16",
  talk: "M4 5h16v11H11l-5 4v-4H4z",
  empty: "M4 13l3-8h10l3 8v6H4zM4 13h5l1 2h4l1-2h5",
  retry: "M20 11a8 8 0 1 0-2 6M20 5v6h-6",
  no_plan:
    "M6 15.5a2.500 2.500 0 1 0 0 5a2.500 2.500 0 0 0 0-5M18 3.5a2.500 2.500 0 1 0 0 5a2.500 2.500 0 0 0 0-5M8.500 18H15a3 3 0 0 0 0-6H9a3 3 0 0 1 0-6h6.500",
};
export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={size > 24 ? 1.8 : 2}
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={PATHS[name]} />
    </svg>
  );
}

export function Arrow() {
  return (
    <svg
      aria-hidden="true"
      width="30"
      height="20"
      viewBox="0 0 30 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="3"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M2 10h25M19 3l8 7-8 7" />
    </svg>
  );
}
