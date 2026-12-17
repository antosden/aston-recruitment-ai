CREATE TABLE IF NOT EXISTS resume_files (
    id uuid PRIMARY KEY,
    object_key text NOT NULL,
    filename text NOT NULL,
    content_type text NOT NULL,
    size_bytes integer NOT NULL CHECK (size_bytes BETWEEN 1 AND 8388608),
    ready boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (object_key, filename)
);

CREATE TABLE IF NOT EXISTS resume_versions (
    id uuid PRIMARY KEY,
    fingerprint text NOT NULL UNIQUE,
    catalogue_id text,
    fields jsonb NOT NULL,
    file_id uuid REFERENCES resume_files(id),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS vacancy_versions (
    id uuid PRIMARY KEY,
    fingerprint text NOT NULL UNIQUE,
    catalogue_id text,
    fields jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS match_results (
    id uuid PRIMARY KEY,
    resume_version_id uuid NOT NULL REFERENCES resume_versions(id),
    vacancy_version_id uuid NOT NULL REFERENCES vacancy_versions(id),
    model_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    threshold double precision NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    threshold_mode text NOT NULL CHECK (threshold_mode IN ('f1', 'strict')),
    decision text NOT NULL,
    card jsonb NOT NULL,
    notice text
);

CREATE INDEX IF NOT EXISTS match_results_history_idx ON match_results (created_at DESC, id DESC);
