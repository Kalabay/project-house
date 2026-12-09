CREATE TABLE pending (
    listing_id text NOT NULL,
    revision integer NOT NULL,
    payload jsonb NOT NULL,
    submitted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (listing_id, revision)
);
CREATE TABLE batches (
    id text PRIMARY KEY,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    received integer NOT NULL,
    suspicious integer NOT NULL,
    status text NOT NULL,
    model_version text NOT NULL
);
CREATE TABLE result_outbox (
    listing_id text NOT NULL,
    revision integer NOT NULL,
    batch_id text NOT NULL REFERENCES batches(id),
    event jsonb NOT NULL,
    sent_at timestamptz,
    PRIMARY KEY (listing_id, revision)
);
CREATE TABLE results (
    listing_id text NOT NULL,
    revision integer NOT NULL,
    batch_id text NOT NULL REFERENCES batches(id),
    event jsonb NOT NULL,
    saved_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (listing_id, revision)
);
CREATE VIEW latest_results AS
SELECT DISTINCT ON (listing_id) * FROM results ORDER BY listing_id, revision DESC;
CREATE TABLE feedback (
    listing_id text NOT NULL,
    revision integer NOT NULL,
    candidate_id text NOT NULL,
    label text NOT NULL CHECK (label IN ('duplicate', 'different', 'unsure')),
    features jsonb NOT NULL,
    reviewed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (listing_id, revision, candidate_id),
    FOREIGN KEY (listing_id, revision) REFERENCES results(listing_id, revision)
);
CREATE VIEW training_labels AS
SELECT f.*, p.submitted_at FROM feedback f JOIN pending p USING (listing_id, revision)
WHERE f.label IN ('duplicate', 'different');
CREATE TABLE model_runs (
    run_id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    version text NOT NULL,
    train_pairs integer NOT NULL,
    human_pairs integer NOT NULL,
    threshold double precision NOT NULL,
    validation jsonb NOT NULL,
    test jsonb NOT NULL,
    promoted boolean NOT NULL
);
CREATE TABLE IF NOT EXISTS training_simulation (
    fraction double precision PRIMARY KEY,
    examples integer NOT NULL,
    metrics jsonb NOT NULL
);
