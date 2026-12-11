# SQL Aggregate Functions and Window Functions - Part I - Solution

# Solution #1:

SELECT

    s1.emp_no, s.salary, s.from_date, s.to_date

FROM

    salaries s

        JOIN

    (SELECT

        emp_no, MIN(from_date) AS from_date

    FROM

        salaries

    GROUP BY emp_no) s1 ON s.emp_no = s1.emp_no

WHERE

    s.from_date = s1.from_date;