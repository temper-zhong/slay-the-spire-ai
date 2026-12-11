// Offline patch of the user's project-local CommunicationMod v1.2.1.
// Adds visible card numbers and player stance; never changes game mechanics.
import javassist.*;
import java.io.*;
import java.util.*;
import java.util.zip.*;

public class PatchBridge {
    public static void main(String[] args) throws Exception {
        ClassPool pool = new ClassPool(true);
        pool.appendClassPath(args[0]);
        pool.appendClassPath(args[1]);
        CtClass cls = pool.get("communicationmod.GameStateConverter");
        cls.getDeclaredMethod("getGameState").insertAfter(
            "{ $_.put(\"stance\", com.megacrit.cardcrawl.dungeons.AbstractDungeon.player.stance.ID); " +
            "  $_.put(\"max_orbs\", new Integer(com.megacrit.cardcrawl.dungeons.AbstractDungeon.player.maxOrbs)); }");
        cls.getDeclaredMethod("convertCardToJson").insertAfter(
            "{ $_.put(\"damage\", new Integer($1.damage)); " +
            "  $_.put(\"block\", new Integer($1.block)); " +
            "  $_.put(\"magic_number\", new Integer($1.magicNumber)); " +
            "  $_.put(\"base_damage\", new Integer($1.baseDamage)); " +
            "  $_.put(\"base_block\", new Integer($1.baseBlock)); }");
        byte[] patched = cls.toBytecode();
        ZipFile input = new ZipFile(args[0]);
        ZipOutputStream output = new ZipOutputStream(new FileOutputStream(args[2]));
        Enumeration<? extends ZipEntry> entries = input.entries();
        byte[] buffer = new byte[65536];
        while (entries.hasMoreElements()) {
            ZipEntry entry = entries.nextElement();
            output.putNextEntry(new ZipEntry(entry.getName()));
            if (entry.getName().equals("communicationmod/GameStateConverter.class")) {
                output.write(patched);
            } else {
                InputStream stream = input.getInputStream(entry);
                int n;
                while ((n = stream.read(buffer)) != -1) output.write(buffer, 0, n);
                stream.close();
            }
            output.closeEntry();
        }
        output.close();
        input.close();
        System.out.println("Patched visible card numbers and stance: " + args[2]);
    }
}
