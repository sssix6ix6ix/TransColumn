COPY (
    SELECT ip, mac, inet_send(ip) AS raw_ip, macaddr_send(mac) AS raw_mac
    FROM (VALUES
        (1, '192.0.2.129/0'::inet, '00:01:02:80:fe:ff'::macaddr),
        (2, '2001:db8:1234:5678::abcd/64', NULL),
        (3, NULL, 'ff:ff:ff:ff:ff:ff'),
        (4, '255.255.255.255/32', '00:00:00:00:00:00'),
        (5, 'ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff/0', 'aa:bb:cc:dd:ee:ff'),
        (6, '::ffff:192.0.2.129/128', 'ff:ee:dd:cc:bb:aa'),
        (7, '192.0.2.129/25', '00:01:02:80:fe:ff'),
        (8, '::/128', NULL),
        (9, NULL, NULL)
    ) AS t(n, ip, mac) ORDER BY n
) TO STDOUT (FORMAT BINARY);
