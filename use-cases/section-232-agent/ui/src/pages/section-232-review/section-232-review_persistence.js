import { getBrowserStorage, readJsonStorage, removeStorageItem } from "../../utils/storage.js";

import { trimText } from "./section-232-review_shared.js";

const PUBLISHED_BY_STORAGE_KEY = "section232.review.publishedBy";
const SETTINGS_DRAFT_BATCH_STORAGE_KEY = "section232.settings.currentDraftBatch";

/**
 * Remove the "Published by" name typed in older builds.
 *
 * The publisher is now the signed-in user, recorded by the API, so the stored
 * value is obsolete and is deleted once.
 */
export function clearLegacyPublishedBy() {
  removeStorageItem(PUBLISHED_BY_STORAGE_KEY);
}

export function clearPersistedSettingsDraftBatch(batchId) {
  const normalizedBatchId = trimText(batchId);
  const storage = getBrowserStorage();
  if (!storage) return;
  const parsed = readJsonStorage(SETTINGS_DRAFT_BATCH_STORAGE_KEY);
  if (!parsed) {
    return;
  }
  if (!normalizedBatchId || trimText(parsed.batch_id) === normalizedBatchId) {
    removeStorageItem(SETTINGS_DRAFT_BATCH_STORAGE_KEY);
  }
}
