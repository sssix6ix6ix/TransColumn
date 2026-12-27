COPY (
    SELECT CASE i WHEN 0 THEN '-2147483648'::int WHEN 1 THEN 2147483647
                  WHEN 3 THEN NULL ELSE -i END AS n,
           CASE i WHEN 0 THEN '9223372036854775807'::bigint WHEN 1 THEN '-9223372036854775808'::bigint
                  WHEN 4 THEN NULL ELSE 4294967296 + i END AS big,
           CASE WHEN i NOT IN (2, 9) THEN i % 2 = 0 END AS flag,
           CASE i WHEN 0 THEN '00112233-4455-6677-8899-aabbccddeeff'::uuid
                  WHEN 5 THEN NULL ELSE lpad(i::text, 32, '0')::uuid END AS id
    FROM generate_series(0, 9) AS i ORDER BY i
) TO STDOUT (FORMAT BINARY);
