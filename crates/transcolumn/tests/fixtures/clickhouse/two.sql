SELECT
    toInt32(toInt64(number) - 2) AS id,
    bitNot(number) AS big,
    toFloat64(number) / 2 AS ratio,
    if(number % 2, NULL, toInt16(number * 10)) AS score,
    arrayElement(['', 'a', unhex('00ff'), repeat('b', 130), 'я'], number + 1) AS raw,
    if(number IN (1, 3), NULL, if(number = 0, '', toString(number))) AS label
FROM numbers(5)
SETTINGS max_threads = 1, max_block_size = 3
