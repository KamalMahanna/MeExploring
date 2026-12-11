# SQK Temporary Tables - Application - Solution

# Solution #1:

CREATE TEMPORARY TABLE male_max_salaries

SELECT

    s.emp_no, MAX(s.salary)

FROM

    salaries s

        JOIN

    employees e ON e.emp_no = s.emp_no AND e.gender = 'M'

GROUP BY s.emp_no;



# Solution #2:

SELECT

    *

FROM

    male_max_salaries;