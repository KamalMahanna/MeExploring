# SQL Temporary Tables - Extra Features - Solution

# Solution #1:

CREATE TEMPORARY TABLE dates

SELECT

    NOW(),

    DATE_SUB(NOW(), INTERVAL 2 MONTH) AS two_months_earlier,

    DATE_SUB(NOW(), INTERVAL -2 YEAR) AS two_years_later;



# Solution #2:

SELECT

    *

FROM

    dates dates;



# Solution #3:

WITH cte AS (SELECT

    NOW(),

    DATE_SUB(NOW(), INTERVAL 2 MONTH) AS cte_a_month_earlier,

    DATE_SUB(NOW(), INTERVAL -2 YEAR) AS cte_a_year_later)

SELECT * FROM dates d1 JOIN cte c;



# Solution #4:

WITH cte AS (SELECT

    NOW(),

    DATE_SUB(NOW(), INTERVAL 1 MONTH) AS cte_a_month_earlier,

    DATE_SUB(NOW(), INTERVAL -1 YEAR) AS cte_a_year_later)

SELECT * FROM dates UNION SELECT * FROM cte;



# Solution #5:

DROP TABLE IF EXISTS male_max_salaries;

DROP TABLE IF EXISTS dates;