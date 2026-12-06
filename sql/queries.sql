-- 1. Churn and revenue by plan
SELECT p.plan_name, COUNT(*) subscribers, ROUND(AVG(s.churned)*100,2) churn_pct, SUM(s.monthly_recharge_inr) monthly_revenue FROM subscribers s JOIN plans p USING(plan_id) GROUP BY p.plan_id ORDER BY churn_pct DESC;
-- 2. City-level churn
SELECT city, COUNT(*) subscribers, SUM(churned) churned, ROUND(AVG(churned)*100,2) churn_pct FROM subscribers GROUP BY city ORDER BY churn_pct DESC;
-- 3. Monthly recharge success and revenue
SELECT substr(recharge_date,1,7) AS month, COUNT(*) attempts, SUM(CASE WHEN status='success' THEN 1 ELSE 0 END) successes, SUM(CASE WHEN status='success' THEN amount_inr ELSE 0 END) successful_revenue FROM recharges GROUP BY month ORDER BY month;
-- 4. Payment mode and auto-renew comparison
SELECT COALESCE(payment_mode,'Unknown') payment_mode, auto_renew, COUNT(*) subscribers, ROUND(AVG(churned)*100,2) churn_pct FROM subscribers GROUP BY payment_mode,auto_renew ORDER BY churn_pct DESC;
-- 5. Failed recharge frequency and churn
WITH failures AS (SELECT subscriber_id,COUNT(*) failed FROM recharges WHERE status='failed' GROUP BY subscriber_id) SELECT COALESCE(f.failed,0) failed_recharges, COUNT(*) subscribers, ROUND(AVG(s.churned)*100,2) churn_pct FROM subscribers s LEFT JOIN failures f USING(subscriber_id) GROUP BY COALESCE(f.failed,0) ORDER BY failed_recharges;
-- 6. Priority accounts based on observable support and recharge indicators
WITH failures AS (SELECT subscriber_id,COUNT(*) failed FROM recharges WHERE status='failed' GROUP BY subscriber_id) SELECT s.subscriber_id,s.city,s.plan_id,s.support_calls_90d,COALESCE(f.failed,0) failed_recharges FROM subscribers s LEFT JOIN failures f USING(subscriber_id) ORDER BY s.support_calls_90d DESC,failed_recharges DESC,s.subscriber_id LIMIT 20;
