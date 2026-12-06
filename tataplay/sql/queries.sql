-- Query 1: churn rate and subscriber count per plan
SELECT p.plan_name, COUNT(*) AS subscribers, SUM(s.churned) AS churned,
       ROUND(100.0 * AVG(s.churned), 2) AS churn_pct
FROM subscribers s JOIN plans p ON p.plan_id = s.plan_id
GROUP BY p.plan_name ORDER BY churn_pct DESC;

-- Query 2: failed vs successful recharges per payment mode
SELECT COALESCE(s.payment_mode, 'Unknown') AS payment_mode,
       SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END) AS success,
       SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END) AS failed,
       ROUND(100.0 * SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS failed_pct
FROM recharges r JOIN subscribers s ON s.subscriber_id = r.subscriber_id
GROUP BY COALESCE(s.payment_mode, 'Unknown') ORDER BY failed_pct DESC;

-- Query 3: top 5 subscribers by number of failed recharges (window function rank)
SELECT subscriber_id, failed, RANK() OVER (ORDER BY failed DESC) AS rnk
FROM (SELECT subscriber_id, COUNT(*) AS failed FROM recharges WHERE status = 'failed' GROUP BY subscriber_id)
ORDER BY rnk, subscriber_id LIMIT 5;

-- Query 4: average tenure and monthly recharge by city for churned vs retained subscribers
SELECT city, churned, COUNT(*) AS subscribers, ROUND(AVG(tenure_months), 2) AS avg_tenure,
       ROUND(AVG(monthly_recharge_inr), 2) AS avg_monthly_recharge
FROM subscribers GROUP BY city, churned ORDER BY city, churned;
