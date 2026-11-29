# TrackPro Release Notes — Version 4.2

Release date: 3 November 2025.

## New features
- Bulk label printing: print up to 200 shipping labels at once from the Shipments page.
- Delivery-window alerts: customers can get a WhatsApp or SMS alert 1 hour before delivery.
- New API endpoint `GET /v2/shipments/{id}/events` returns the full event history of a shipment.

## Changes
- The `GET /v1/track` endpoint is deprecated and will be removed on 31 March 2026. Use `/v2/shipments/{id}/events` instead.
- The session timeout for the web dashboard increased from 30 minutes to 60 minutes.
- CSV exports now include the carrier name column.

## Fixes
- Fixed a bug where tracking links showed the wrong time zone for shipments to Singapore.
- Fixed duplicate email notifications when a shipment was re-routed.

## Known issues
- The mobile app may show a blank map on Android 10. A fix is planned for version 4.2.1.
