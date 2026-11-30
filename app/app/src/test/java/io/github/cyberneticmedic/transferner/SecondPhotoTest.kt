package io.github.cyberneticmedic.transferner

import android.app.ActivityManager.RunningAppProcessInfo
import android.app.ApplicationExitInfo
import io.github.cyberneticmedic.transferner.core.CaptureRules
import io.github.cyberneticmedic.transferner.core.Catalog
import io.github.cyberneticmedic.transferner.core.Species
import io.github.cyberneticmedic.transferner.core.Trait
import io.github.cyberneticmedic.transferner.core.Tuning
import io.github.cyberneticmedic.transferner.core.WarningIndex
import io.github.cyberneticmedic.transferner.core.carryCaution
import io.github.cyberneticmedic.transferner.core.sameSpeciesList
import io.github.cyberneticmedic.transferner.ui.ExitPolicy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * D-051 rules around a finished download: two photos fuse only over one species list, and a banner already shown
 * is carried onto a photo identified with another list; and which process exits step the model plan down.
 */
class SecondPhotoTest {
    private val toxic = Trait(part = "berries", category = "toxic", ingestionToxic = 1, severity = "high")
    private val old = Catalog(listOf(
        Species(0, "Sambucus canadensis", "elderberry", "Sambucus", "Adoxaceae"),
        Species(1, "Cicuta maculata", "water hemlock", "Cicuta", "Apiaceae", traits = listOf(toxic)),
        Species(2, "Phytolacca americana", "pokeweed", "Phytolacca", "Phytolaccaceae", traits = listOf(toxic)),
        Species(3, "Quercus alba", "white oak", "Quercus", "Fagaceae"),
    ))
    // a later bundle: another order, one species more, pokeweed gone
    private val new = Catalog(listOf(
        Species(0, "Quercus alba", "white oak", "Quercus", "Fagaceae"),
        Species(1, "Quercus rubra", "red oak", "Quercus", "Fagaceae"),
        Species(2, "Sambucus canadensis", "elderberry", "Sambucus", "Adoxaceae"),
        Species(3, "Cicuta maculata", "water hemlock", "Cicuta", "Apiaceae", traits = listOf(toxic)),
        Species(4, "Mentha arvensis", "wild mint", "Mentha", "Lamiaceae"),
    ))

    @Test fun fusionNeedsTheSameSpeciesList() {
        assertTrue(sameSpeciesList(old, old))
        assertTrue("0.7 -> 0.8: same names, new thumbnail credits", sameSpeciesList(old, old.copy(species = old.species.map { it.copy(common = it.common + " ") })))
        assertFalse(sameSpeciesList(old, new))
        assertFalse(sameSpeciesList(old, old.copy(species = old.species.reversed())))
    }

    @Test fun theFirstPhotosBannerIsCarriedOntoAnotherSpeciesList() {
        val oldRules = CaptureRules(old, WarningIndex(old), Tuning())
        val first = oldRules.analyze(floatArrayOf(0.5f, 0.3f, 0.15f, 0.05f), null).caution
        assertTrue(first.show)
        val newRules = CaptureRules(new, WarningIndex(new), Tuning())
        val carried = carryCaution(first, new) { newRules.summary(it) }
        assertTrue("never drop a banner already shown (D-038)", carried.show)
        assertEquals(first.strong, carried.strong)
        // Cicuta moves to its index in the new list; pokeweed is not in it, so it loses its row but not the banner
        assertEquals(listOf("Cicuta maculata" to 3), carried.inTop.map { it.first.species.name to it.first.species.i })
        assertEquals(0.3f, carried.inTop.single().first.p, 0f)
        assertTrue(carried.inTop.single().second.toxic)
        val second = newRules.analyze(floatArrayOf(0.9f, 0.05f, 0.03f, 0.01f, 0.01f), null).caution
        val both = io.github.cyberneticmedic.transferner.core.Caution.union(listOf(second, carried))
        assertTrue(both.show)
        assertTrue(both.inTop.any { it.first.species.name == "Cicuta maculata" })
    }

    @Test fun onlyExitsThatCanBlameTheModelStepThePlanDown() {
        val fg = RunningAppProcessInfo.IMPORTANCE_FOREGROUND
        val bg = RunningAppProcessInfo.IMPORTANCE_CACHED
        val fgs = RunningAppProcessInfo.IMPORTANCE_FOREGROUND_SERVICE
        assertTrue(ExitPolicy.blamesModel(ApplicationExitInfo.REASON_CRASH_NATIVE, bg))
        assertTrue(ExitPolicy.blamesModel(ApplicationExitInfo.REASON_CRASH, fg))
        assertTrue(ExitPolicy.blamesModel(ApplicationExitInfo.REASON_ANR, fg))
        assertTrue("on screen, a low-memory kill during a load is the model's", ExitPolicy.blamesModel(ApplicationExitInfo.REASON_LOW_MEMORY, fg))
        assertFalse(ExitPolicy.blamesModel(ApplicationExitInfo.REASON_LOW_MEMORY, bg))
        assertFalse("under the download service", ExitPolicy.blamesModel(ApplicationExitInfo.REASON_LOW_MEMORY, fgs))
        assertFalse("Task Manager Stop", ExitPolicy.blamesModel(ApplicationExitInfo.REASON_USER_REQUESTED, fg))
        assertFalse(ExitPolicy.blamesModel(ApplicationExitInfo.REASON_PACKAGE_UPDATED, fg))
        assertFalse("swipe from Recents", ExitPolicy.blamesModel(ApplicationExitInfo.REASON_OTHER, bg))
    }
}
