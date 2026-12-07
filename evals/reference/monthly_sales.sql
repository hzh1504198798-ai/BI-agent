SELECT substr(o.order_purchase_timestamp, 1, 7) AS month,
       SUM(i.price) AS sales_cents,
       COUNT(DISTINCT o.order_id) AS order_count
FROM orders o
JOIN order_items i ON i.order_id = o.order_id
WHERE o.order_status = 'delivered'
  AND o.order_purchase_timestamp >= ?
  AND o.order_purchase_timestamp < ?
GROUP BY month
ORDER BY month;
