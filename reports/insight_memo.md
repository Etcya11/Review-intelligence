# UPI and payments apps: what users are telling you
*24,572 Play Store reviews, 29 Jul 2021 to 18 Nov 2021. Generated 09 Dec 2026.*

| App | Reviews | Avg rating | 1 to 2 stars |
|---|---|---|---|
| Paytm | 20,000 | 3.42 | 36% |
| PhonePe | 2,607 | 3.21 | 41% |
| Google Pay | 1,965 | 2.27 | 65% |

## Google Pay
**1. Card addition failures** (payments)  
17.7% of reviews, 2.9x competitors, avg 1.6 stars, steady over the last 4 weeks.  
> "Super handy to be able to pay for stuff without carrying my cards around with me. I had a problem with this app earlier this year but it's because I keep my driver's license in my phone case and the RFID chip in my licen"

*Recommendation:* Deploy a real‑time card validation service with explicit error codes and an in‑app retry flow for failed additions, then monitor the card‑addition failure rate (target <5%) and the associated review rating (aim >3.5) over the next quarter.

**2. Device security compliance failure** (security and fraud)  
12.3% of reviews, 2.6x competitors, avg 1.9 stars, steady over the last 4 weeks.  
> "Works good. Phone just has to be unlocked to work. been using for year just got it on my galaxy 4 watch and works good. had to go into settings of the watch... (not on phone) go to where you see NFC click that and Select"

*Recommendation:* Introduce an opt‑in “legacy mode” that lets users on devices flagged as rooted or non‑compliant complete a secondary device‑attestation flow to enable Google Pay, and track the quarterly drop in the “Device security compliance failure” review mentions and a 0.2‑point rise in the app’s average rating as success metrics.

**3. Device compatibility failures** (app performance)  
11.1% of reviews, 2.7x competitors, avg 2.1 stars, steady over the last 4 weeks.  
> "Remember when this app use to allow you to use multiple profiles, and you could have it set up to automatically transfer payments to a bank account so you didn't have to do it manually? I do. Man, those were the days, no"

*Recommendation:* Launch a quarterly device‑compatibility audit that prioritizes the top 5 Android models causing failures, release targeted hot‑fixes and a clear compatibility FAQ, and measure success by a 30% drop in "device compatibility" negative reviews and a 0.3‑point rise in the app’s average rating within the next quarter.

*Spike to watch:* **Ticket booking and storage failures** jumped to 11.8% of reviews in the week of 13 Sep right after version 2.134.392709498 (baseline 4.5%).

## PhonePe
**1. Mobile recharge extra fee** (bills and recharge)  
9.2% of reviews, 2.5x competitors, avg 1.4 stars, steady over the last 4 weeks.  
> "It is a good app but PhonePe charges me an extra fee inclusive of GST for recharges on their platform. They said it is a fee for usage of the platform. That is why I have given two stars. My previous review was deleted."

*Recommendation:* Eliminate the opaque "platform convenience fee" for mobile recharges (or replace it with a transparent GST‑only charge) and update the UI to highlight any mandatory fees; measure success by dropping the "extra fee" complaint share from 9.2% to <5% and lifting the recharge‑related rating above 3.0 within the quarter.

**2. Payment failures and no support** (payments)  
3.0% of reviews, 1.4x competitors, avg 1.1 stars, steady over the last 4 weeks.  
> "Worst payments app ever seen payment fails many time even though you have a stable connection and then they delays money that got transacted from bank but not reached to the receiver i have been waiting for my money from"

*Recommendation:* Launch a 24/7 in‑app chat support channel focused on payment‑failure cases and add automated alerts for transactions stuck >24 hrs, then track the drop in the share of 1‑star reviews mentioning payment failures from 3.0% to ≤1.5% and a rise in the average rating of those reviews to ≥3 within the quarter.

**3. Money deducted, transaction failed** (payments)  
3.5% of reviews, 0.9x competitors, avg 1.7 stars, steady over the last 4 weeks.  
> "Now a days, I don't know what's happening transactions are not getting done properly and it is showing that transaction limit is crossed after one or two transactions. Please consider this and solve it. Let me know limit"

*Recommendation:* Deploy an automated real‑time reconciliation system that flags debited‑but‑failed UPI payments and instantly initiates refunds, then monitor the drop in “money deducted, transaction failed” review mentions (aim for <1% of reviews) and the average refund processing time (target <2 hours) as success metrics.

## Paytm
**1. Money deducted, transaction failed** (payments)  
6.4% of reviews, 1.7x competitors, avg 1.7 stars, steady over the last 4 weeks.  
> "I have been using paytm postpaid since a long time, and never did for once I had failed to pay the outstandings. But even after paying all the outstanding amount on time it had ruined my cibil score. Was never expected t"

*Recommendation:* Implement an automated real‑time refund trigger for failed UPI transactions and add an in‑app status page for users to track refunds; success will be shown by reducing the “money deducted, transaction failed” review share from 6.4% to under 5% and raising the average rating of those reviews to ≥3 within the quarter.

**2. Payment failures and no support** (payments)  
2.7% of reviews, 1.3x competitors, avg 1.1 stars, steady over the last 4 weeks.  
> "The worst payment app. I have done the recharge of jio the money get deducted from my account while the services are not given. They are not giving refund also. When the transaction go smoothly it is ok but whenever ther"

*Recommendation:* Launch an in‑app 24/7 live‑chat support channel and a real‑time payment‑status dashboard to address failed transactions; success will be shown by a 30% reduction in negative reviews mentioning payment failures and a 15% increase in support‑response CSAT within the next quarter.

**3. Poor customer support experience** (customer support)  
3.0% of reviews, 2.2x competitors, avg 1.3 stars, steady over the last 4 weeks.  
> "From last few days im not able to recharge mobile numbers nor can pay insurance it's always showing can't find content for this request. Try again later. What is this even customer care no is not there for registering th"

*Recommendation:* Implement a dedicated in‑app live‑chat support channel with a 24‑hour resolution SLA; success will be measured by dropping the “poor customer support” review share below 1% and raising the support‑related CSAT score to ≥4.0/5.

*Spike to watch:* **Rewards ineffective and missing** jumped to 1.6% of reviews in the week of 11 Oct (baseline 0.4%).
