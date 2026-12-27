COPY (
    SELECT instant AT TIME ZONE zone AS wall, instant
    FROM (VALUES
        (1, TIMESTAMPTZ '1969-12-31 23:59:59.999999+00', 'UTC'),
        (2, TIMESTAMPTZ '1970-01-01 00:00:00+00', 'UTC'),
        (3, TIMESTAMPTZ '1970-01-01 00:00:00.000001+00', 'UTC'),
        (4, TIMESTAMPTZ '1999-12-31 23:59:59.999999+00', 'UTC'),
        (5, TIMESTAMPTZ '2000-01-01 00:00:00+00', 'UTC'),
        (6, TIMESTAMPTZ '2000-01-01 00:00:00.000001+00', 'UTC'),
        (7, NULL, 'UTC'),
        -- The clock reads 01:30 twice when daylight saving time ends.
        (8, TIMESTAMPTZ '2024-11-03 05:30:00.123456+00', 'America/New_York'),
        (9, TIMESTAMPTZ '2024-11-03 06:30:00.123456+00', 'America/New_York'),
        (10, TIMESTAMPTZ '2025-01-01 00:00:00+00', NULL)
    ) AS t(n, instant, zone)
    ORDER BY n
) TO STDOUT (FORMAT BINARY);
